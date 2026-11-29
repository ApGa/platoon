"""The ``platoon-react`` harness: its options, its tool-call answers, its limit and the text it ends with, the last
two through the real gateway and env service on number search (as ``test_codeact_rollouts.py``).  Its handoff to a
terminal tool runs on TextCraft-Synth, in the TextCraft extension's tests (``test_textcraft_react.py``)."""

from __future__ import annotations

import json
from typing import Any

import pytest
from inline_runs import open_service_task, run_tree
from test_codeact_rollouts import NUMBER_SEARCH

from platoon.envs.service import ToolResult
from platoon.harness.agent import LIMIT_MESSAGE, AgentResult, ChatReply
from platoon.harness.builtin.react import ReactOptions, answer_tool_calls

WRONG_GUESS = '<tool_call>\n{"name": "guess", "arguments": {"number": -1}}\n</tool_call>'


class FakeTools:
    """The ``call_tool`` part of an agent context: a canned result per tool name, and the calls made."""

    def __init__(self, **results: ToolResult) -> None:
        self.results = results
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self.calls.append((name, arguments))
        return self.results[name]


def _reply(*calls: tuple[str, str]) -> ChatReply:
    """A reply that calls ``(name, raw JSON arguments)`` in order, with ids ``c0``, ``c1``, ..."""

    tool_calls = [
        {"id": f"c{index}", "type": "function", "function": {"name": name, "arguments": arguments}}
        for index, (name, arguments) in enumerate(calls)
    ]
    return ChatReply("call", {"role": "assistant", "content": None, "tool_calls": tool_calls}, "tool_calls")


# ---------------------------------------------------------------------------- options


def test_react_options_are_typed_and_default_to_none_set():
    assert ReactOptions.from_mapping(None) == ReactOptions() == ReactOptions(system_prompt=None, sampling={})
    options = ReactOptions.from_mapping({"system_prompt": "Be brief.", "sampling": {"temperature": 0.5}})
    assert (options.system_prompt, options.sampling) == ("Be brief.", {"temperature": 0.5})
    assert ReactOptions.from_mapping({"sampling": None}).sampling == {}


def test_react_options_reject_unknown_keys_such_as_the_dropped_max_turns():
    # ctx.max_steps is the one step budget; max_turns was a second one.
    with pytest.raises(ValueError, match=r"Unknown platoon-react harness options \['max_turns'\]"):
        ReactOptions.from_mapping({"max_turns": 3})


@pytest.mark.asyncio
async def test_a_config_that_still_sets_max_turns_fails_the_agent_with_a_clear_error(make_gateway):
    gateway, sampler = make_gateway(lambda prompt: WRONG_GUESS)
    task, session = await open_service_task(NUMBER_SEARCH, "val:6")

    run = await run_tree(gateway, "platoon-react", session, task, max_steps=12, options={"max_turns": 3})

    assert run.result.status == "error" and "Unknown platoon-react harness options ['max_turns']" in run.result.error
    assert sampler.calls == []


# ---------------------------------------------------------------------------- answering tool calls


@pytest.mark.asyncio
async def test_tool_calls_are_answered_in_order_with_each_results_text():
    image = ToolResult([{"type": "text", "text": "a chart:"}, {"type": "image", "mimeType": "image/png", "data": ""}])
    tools = FakeTools(guess=ToolResult.text("Too low"), plot=image)

    messages, finished = await answer_tool_calls(tools, _reply(("guess", '{"number": 3}'), ("plot", "")))

    assert tools.calls == [("guess", {"number": 3}), ("plot", {})]  # no arguments is an empty object
    assert messages == [
        {"role": "tool", "tool_call_id": "c0", "content": "Too low"},
        {"role": "tool", "tool_call_id": "c1", "content": "a chart:\n[image/png]"},  # ToolResult.as_text
    ]
    assert finished is None


@pytest.mark.asyncio
async def test_a_call_with_bad_arguments_is_answered_without_reaching_the_env():
    tools = FakeTools(guess=ToolResult.text("Too high"))

    messages, finished = await answer_tool_calls(
        tools, _reply(("guess", "{not json"), ("guess", "[1]"), ("guess", json.dumps({"number": 9})))
    )

    assert tools.calls == [("guess", {"number": 9})]
    assert [message["content"].split(":")[0] for message in messages[:2]] == ["Invalid arguments"] * 2
    assert messages[1]["content"] == "Invalid arguments: tool arguments must be a JSON object"
    assert messages[2] == {"role": "tool", "tool_call_id": "c2", "content": "Too high"} and finished is None


@pytest.mark.asyncio
async def test_a_result_that_finishes_the_episode_ends_the_answers():
    done = ToolResult([{"type": "text", "text": "Correct!"}], finished=True)
    tools = FakeTools(guess=done, other=ToolResult.text("never asked"))

    messages, finished = await answer_tool_calls(tools, _reply(("guess", '{"number": 5}'), ("other", "{}")))

    assert finished is done and tools.calls == [("guess", {"number": 5})]  # the call after it is not made
    assert messages == [{"role": "tool", "tool_call_id": "c0", "content": "Correct!"}]


# ---------------------------------------------------------------------------- rollouts


@pytest.mark.asyncio
@pytest.mark.parametrize(("max_steps", "calls"), [(2, 2), (3, 3)])
async def test_react_ends_with_the_shared_limit_message(make_gateway, max_steps, calls):
    gateway, sampler = make_gateway(lambda prompt: WRONG_GUESS)
    task, session = await open_service_task(NUMBER_SEARCH, "val:6")

    run = await run_tree(gateway, "platoon-react", session, task, max_steps=max_steps)

    assert run.result == AgentResult("limit", error=LIMIT_MESSAGE)
    assert len(sampler.calls) == calls and run.root.error_message == LIMIT_MESSAGE


@pytest.mark.asyncio
async def test_react_ends_with_the_text_of_the_result_that_finished_the_episode(make_gateway):
    from platoon.envs.number_search.env import task_specs

    target = task_specs("val")[4]["misc"]["target"]
    gateway, sampler = make_gateway(
        lambda prompt: f'<tool_call>\n{{"name": "guess", "arguments": {{"number": {target}}}}}\n</tool_call>'
    )
    task, session = await open_service_task(NUMBER_SEARCH, "val:4")

    run = await run_tree(gateway, "platoon-react", session, task, max_steps=3)

    assert run.result == AgentResult("completed", final_message=f"You guessed the number {target} correctly!")
    assert len(sampler.calls) == 1


def test_react_extended_options_validation():
    opts = ReactOptions.from_mapping(
        {
            "stop_on_unparsed_tool_call": True,
            "condenser_max_tokens": 1000,
            "context_window_tokens": 4096,
            "reply_reserve_tokens": 512,
        }
    )
    assert opts.stop_on_unparsed_tool_call is True
    assert opts.condenser_max_tokens == 1000
    assert opts.context_window_tokens == 4096
    assert opts.reply_reserve_tokens == 512

    with pytest.raises(ValueError, match="stop_on_unparsed_tool_call"):
        ReactOptions.from_mapping({"stop_on_unparsed_tool_call": "yes"})
    with pytest.raises(ValueError, match="condenser_max_tokens"):
        ReactOptions.from_mapping({"condenser_max_tokens": -1})
    with pytest.raises(ValueError, match="context_window_tokens"):
        ReactOptions.from_mapping({"context_window_tokens": -10})
    with pytest.raises(ValueError, match="reply_reserve_tokens"):
        ReactOptions.from_mapping({"reply_reserve_tokens": -1})


@pytest.mark.asyncio
async def test_react_stop_on_unparsed_tool_call_and_condensation():
    from platoon.harness.builtin.react import condense_messages, fit_context, react

    class _FakeCtx:
        def __init__(self, replies: list[ChatReply], options: dict[str, Any]):
            from types import SimpleNamespace

            self.instruction = "Solve it."
            self.max_steps = 5
            self.budget = SimpleNamespace(remaining=lambda: 10)
            self.options = options
            self.replies = list(replies)
            self.chat_calls: list[tuple[str, list[dict[str, Any]]]] = []

        async def list_tools(self):
            return []

        async def chat(self, messages, *, tools=None, kind="policy", **sampling):
            del tools, sampling
            self.chat_calls.append((kind, list(messages)))
            return self.replies.pop(0)

        async def call_tool(self, name, arguments):
            return ToolResult.text(f"{name}:{arguments}")

        async def finish(self, answer):
            return ToolResult.text(answer, finished=True)

    # Unparsed tool call stops episode immediately as completed (so it is graded, not dropped as infra error).
    bad_reply = ChatReply(
        "c0",
        {"role": "assistant", "content": "<tool_call>bad"},
        "stop",
        unparsed_tool_calls=1,
    )
    ctx = _FakeCtx([bad_reply], {"stop_on_unparsed_tool_call": True})
    result = await react(ctx)  # type: ignore[arg-type]
    assert result.status == "completed"
    assert result.error == "unparsed tool call"

    # Condensation summarizes older middle turns in place via an aux call.
    aux_reply = ChatReply("aux0", {"role": "assistant", "content": "Summary of earlier work."}, "stop")
    ctx2 = _FakeCtx([aux_reply], {})
    long_history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "initial task"},
        {"role": "assistant", "content": "step 1 " * 200},
        {"role": "tool", "tool_call_id": "t1", "content": "obs 1 " * 200},
        {"role": "assistant", "content": "step 2 " * 200},
        {"role": "tool", "tool_call_id": "t2", "content": "obs 2 " * 200},
        {"role": "assistant", "content": "step 3"},
        {"role": "tool", "tool_call_id": "t3", "content": "obs 3"},
    ]
    before_len = len(long_history)
    condensed = await condense_messages(ctx2, long_history, None, {}, condenser_max_tokens=400)  # type: ignore[arg-type]
    assert condensed is True
    assert ctx2.chat_calls and ctx2.chat_calls[0][0] == "aux"
    assert len(long_history) < before_len
    assert any("Summary of earlier work." in str(m.get("content", "")) for m in long_history)

    # fit_context elides older tool outputs in place to respect context_window_tokens - reply_reserve_tokens.
    big_history = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "initial task"},
        {"role": "assistant", "content": "step 1 " * 400},
        {"role": "tool", "tool_call_id": "t1", "content": "obs 1 " * 400},
        {"role": "assistant", "content": "step 2 " * 400},
        {"role": "tool", "tool_call_id": "t2", "content": "obs 2 " * 400},
        {"role": "assistant", "content": "step 3 " * 400},
        {"role": "tool", "tool_call_id": "t3", "content": "obs 3 " * 400},
    ]
    elided = fit_context(big_history, None, context_window_tokens=3000, reply_reserve_tokens=200)
    assert elided > 0
    assert any("earlier" in str(m.get("content", "")) for m in big_history)
