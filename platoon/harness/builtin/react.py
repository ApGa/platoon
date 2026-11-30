"""The ``platoon-react`` function harness: a minimal tool-calling loop over ``ctx.chat``.

The env's tools go to the model as OpenAI tools, and every tool call it makes is answered
through ``ctx.call_tool`` (:func:`answer_tool_calls`). The agent ends when a tool reports the
episode finished, or when the model answers without calling a tool: that final answer goes
to the env's terminal tool when it has one (which is kept out of the model's tool list, the
way the openreward SDK treats ``@terminal`` tools). It ends with ``limit`` and the
"Exhausted budget" warning (``LIMIT_MESSAGE``) when its budget or ``ctx.max_steps`` runs out.

Options (``harness_options`` in the environment config; unknown keys are an error):
``system_prompt`` (a system message before the instruction), ``sampling`` (Chat
Completions parameters such as ``max_completion_tokens``, which override the rollout's
default sampling, its ``inference_params``), ``stop_on_unparsed_tool_call`` (end the
episode without submitting when a reply contains unparsed tool-call blocks),
``condenser_max_tokens`` (summarize older turns with an ``aux`` call when the estimated
prompt exceeds this token budget; 0 disables), ``context_window_tokens`` (hard prompt
budget backstop that elides old tool outputs and earlier reasoning; 0 disables) and
``reply_reserve_tokens`` (tokens reserved for the model reply under ``context_window_tokens``).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING, Any

from platoon.harness.agent import (
    LIMIT_MESSAGE,
    AgentContext,
    AgentResult,
    ChatReply,
    out_of_steps,
    terminal_arguments,
    terminal_tool,
)
from platoon.harness.function import harness

if TYPE_CHECKING:
    from platoon.envs.service import ToolResult, ToolSpec

_CONTEXT_MARGIN_TOKENS = 1024
_EVENT_CLIP_CHARS = 6000
_ELIDED_TOOL = "[earlier tool output removed to fit the context window ({n} characters)]"
_ELIDED_REPLY = "[earlier reply text removed to fit the context window ({n} characters)]"
_SUMMARY_HEAD = "[Summary of the earlier part of this conversation, condensed to fit the context window]\n"
_SUMMARY_PROMPT = (
    "You are condensing the history of an AI agent working on a task, so that it can continue in a fresh "
    "context window. Below are the task and the agent's earlier steps (its tool calls and the results). "
    "Write a summary that lets the agent continue without the original steps:\n"
    "- the task's goal and every requirement or constraint learned so far;\n"
    "- what has been done, step by step, and its outcome (files written, records changed, ...);\n"
    "- every concrete value it may need again, exactly: names, ids, paths, URLs, numbers, dates;\n"
    "- what failed or did not work, and why;\n"
    "- what remains to be done, and the planned next step.\n"
    "Write the summary only, as plain text, with no tool calls."
)


@dataclass(frozen=True)
class ReactOptions:
    """The ``platoon-react`` harness options (see the module docstring); unknown keys are an error."""

    system_prompt: str | None = None
    sampling: Mapping[str, Any] = field(default_factory=dict)
    stop_on_unparsed_tool_call: bool = False
    condenser_max_tokens: int = 0
    context_window_tokens: int = 0
    reply_reserve_tokens: int = 0

    @classmethod
    def from_mapping(cls, options: Mapping[str, Any] | None) -> ReactOptions:
        options = dict(options or {})
        known = {item.name for item in fields(cls)}
        unknown = sorted(set(options) - known)
        if unknown:
            raise ValueError(f"Unknown platoon-react harness options {unknown}; known: {sorted(known)}")
        options["sampling"] = dict(options.get("sampling") or {})
        stop_unparsed = options.get("stop_on_unparsed_tool_call", False)
        if not isinstance(stop_unparsed, bool):
            raise ValueError(f"stop_on_unparsed_tool_call must be a bool, got {stop_unparsed!r}")
        for key in ("condenser_max_tokens", "context_window_tokens", "reply_reserve_tokens"):
            val = options.get(key, 0)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{key} must be a non-negative integer, got {val!r}")
        return cls(**options)


def _estimate_tokens(obj: Any) -> int:
    text = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str)
    return int((len(text) / 3.0) * 1.1)


def _clip_text(text: str, token_limit: int) -> str:
    keep = max(token_limit * 3 // 2, 200)
    if len(text) <= 2 * keep:
        return text
    removed = len(text) - 2 * keep
    return (
        text[:keep]
        + f"\n[... {removed} characters of this output removed to fit the context window ...]\n"
        + text[-keep:]
    )


def _event_text(message: Mapping[str, Any]) -> str:
    role = message.get("role")
    parts: list[str] = []
    if message.get("content"):
        parts.append(str(message["content"]))
    for call in message.get("tool_calls") or ():
        fn = call.get("function", {}) if isinstance(call, Mapping) else getattr(call, "function", None)
        name = fn.get("name") if isinstance(fn, Mapping) else getattr(fn, "name", "")
        args = fn.get("arguments") if isinstance(fn, Mapping) else getattr(fn, "arguments", "")
        parts.append(f"[tool call] {name}({args})")
    text = "\n".join(parts)
    if len(text) > _EVENT_CLIP_CHARS:
        half = _EVENT_CLIP_CHARS // 2
        text = text[:half] + f"\n[... {len(text) - _EVENT_CLIP_CHARS} characters ...]\n" + text[-half:]
    label = {"assistant": "AGENT", "tool": f"TOOL RESULT ({message.get('name', '')})", "user": "USER"}.get(
        str(role), str(role).upper()
    )
    return f"### {label}\n{text}"


def fit_context(
    messages: list[dict[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    *,
    context_window_tokens: int,
    reply_reserve_tokens: int = 0,
) -> int:
    """Elide old tool outputs and earlier reasoning in place so the prompt leaves the reply its reserve."""

    if context_window_tokens <= 0:
        return 0
    budget = context_window_tokens - reply_reserve_tokens - _CONTEXT_MARGIN_TOKENS
    if budget <= 0:
        return 0
    fixed = _estimate_tokens(tools) if tools else 0
    sizes = [_estimate_tokens(message) for message in messages]
    max_single = max(budget // 4, 256)
    for i, message in enumerate(messages):
        if message.get("role") == "tool" and isinstance(message.get("content"), str) and sizes[i] > max_single:
            message["content"] = _clip_text(message["content"], max_single)
            sizes[i] = _estimate_tokens(message)
    if fixed + sum(sizes) <= budget:
        return 0
    target = int(budget * 0.6)
    elided = 0
    tool_idx = [i for i, m in enumerate(messages) if m.get("role") == "tool"][:-2]
    asst_idx = [i for i, m in enumerate(messages) if m.get("role") == "assistant"][:-2]
    all_asst = [i for i, m in enumerate(messages) if m.get("role") == "assistant"]
    all_tool = [i for i, m in enumerate(messages) if m.get("role") == "tool"]
    passes: list[tuple[list[int], str, str | None]] = [
        (tool_idx, "content", _ELIDED_TOOL),
        (asst_idx, "reasoning_content", None),
        (asst_idx, "content", _ELIDED_REPLY),
        (all_asst, "reasoning_content", None),
        (all_tool[:-1], "content", _ELIDED_TOOL),
        (all_asst, "content", _ELIDED_REPLY),
    ]
    for indices, key, note in passes:
        for i in indices:
            if fixed + sum(sizes) <= target:
                return elided
            value = messages[i].get(key)
            if isinstance(value, str) and value and not value.startswith("[earlier "):
                if note is None:
                    messages[i].pop(key, None)
                else:
                    messages[i][key] = note.format(n=len(value))
                sizes[i] = _estimate_tokens(messages[i])
                elided += 1
    return elided


async def condense_messages(
    ctx: AgentContext,
    messages: list[dict[str, Any]],
    tools: Sequence[Mapping[str, Any]] | None,
    sampling: Mapping[str, Any],
    *,
    condenser_max_tokens: int,
    context_window_tokens: int = 0,
    reply_reserve_tokens: int = 0,
) -> bool:
    """Summarize the middle of ``messages`` in place with an ``aux`` call when the prompt exceeds
    ``condenser_max_tokens``."""

    if condenser_max_tokens <= 0:
        return False
    fixed = _estimate_tokens(tools) if tools else 0
    sizes = [_estimate_tokens(message) for message in messages]
    if fixed + sum(sizes) <= condenser_max_tokens:
        return False
    head = 2 if len(messages) > 1 and messages[0].get("role") == "system" else 1
    tail, kept = len(messages), 0
    while tail - 1 > head and kept + sizes[tail - 1] <= condenser_max_tokens // 4:
        tail -= 1
        kept += sizes[tail]
    while tail < len(messages) and messages[tail].get("role") != "assistant":
        tail += 1
    if tail - head < 2:
        return False
    forgotten = messages[head:tail]
    body = _SUMMARY_PROMPT + "\n\n## Task\n" + str(messages[head - 1].get("content", "")) + "\n\n## Earlier steps\n"
    events = [_event_text(message) for message in forgotten]
    prompt_budget = (
        context_window_tokens - reply_reserve_tokens - _CONTEXT_MARGIN_TOKENS
        if context_window_tokens > 0
        else condenser_max_tokens
    )
    budget_chars = max(prompt_budget * 3 - len(body), 1024)
    while events and sum(map(len, events)) > budget_chars:
        events.pop(0)
    try:
        reply = await ctx.chat([{"role": "user", "content": body + "\n\n".join(events)}], kind="aux", **sampling)
    except Exception:
        return False
    summary = (reply.text or "").strip()
    if not summary or reply.unparsed_tool_calls > 0 or reply.finish_reason == "length":
        return False
    messages[head:tail] = [{"role": "user", "content": _SUMMARY_HEAD + summary}]
    return True


def openai_tool(tool: ToolSpec) -> dict[str, Any]:
    """An env tool as an OpenAI Chat Completions function tool."""

    return {
        "type": "function",
        "function": {
            "name": tool.name,
            "description": tool.description,
            "parameters": tool.input_schema or {"type": "object", "properties": {}},
        },
    }


async def answer_tool_calls(ctx: AgentContext, reply: ChatReply) -> tuple[list[dict[str, Any]], ToolResult | None]:
    """Answer ``reply``'s tool calls in order through ``ctx.call_tool``.

    Returns the ``tool`` messages that answer them and the result that reported the episode finished, if one did;
    the calls after that one are not made. A call whose arguments are not a JSON object is answered with
    "Invalid arguments: ..." and never reaches the env.
    """

    messages: list[dict[str, Any]] = []
    for call in reply.tool_calls:
        function = call.get("function") or {}
        try:
            arguments = json.loads(function.get("arguments") or "{}")
            if not isinstance(arguments, Mapping):
                raise ValueError("tool arguments must be a JSON object")
        except ValueError as exc:
            messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": f"Invalid arguments: {exc}"})
            continue
        result = await ctx.call_tool(str(function.get("name", "")), dict(arguments))
        messages.append({"role": "tool", "tool_call_id": call.get("id"), "content": result.as_text()})
        if result.finished:
            return messages, result
    return messages, None


@harness("platoon-react")
async def react(ctx: AgentContext) -> AgentResult:
    """One tool-calling agent: the env's tools go to the model as OpenAI tools, and each tool call is answered with
    the tool's result.

    A reply without tool calls is the final answer, which goes to the env's terminal tool when it has one (that tool
    is kept out of the model's tool list).  A tool that reports the episode finished also ends the agent, and the
    step budget (``ctx.max_steps``) ends it with status ``limit``.

    Options (``harness_options``; unknown keys are an error):

    - ``system_prompt``: a system message before the instruction.
    - ``sampling``: Chat Completions parameters such as ``max_completion_tokens``, which override the rollout's
      default sampling (its ``inference_params``).
    """

    options = ReactOptions.from_mapping(ctx.options)
    tools = await ctx.list_tools()
    terminal = terminal_tool(tools)
    openai_tools = [openai_tool(tool) for tool in tools if tool is not terminal]
    messages: list[dict[str, Any]] = []
    if options.system_prompt:
        messages.append({"role": "system", "content": str(options.system_prompt)})
    messages.append({"role": "user", "content": ctx.instruction})

    steps = 0
    while True:
        if out_of_steps(ctx, steps):
            return AgentResult("limit", error=LIMIT_MESSAGE)
        if options.condenser_max_tokens > 0 and await condense_messages(
            ctx,
            messages,
            openai_tools,
            options.sampling,
            condenser_max_tokens=options.condenser_max_tokens,
            context_window_tokens=options.context_window_tokens,
            reply_reserve_tokens=options.reply_reserve_tokens,
        ):
            steps += 1
            if out_of_steps(ctx, steps):
                return AgentResult("limit", error=LIMIT_MESSAGE)
        if options.context_window_tokens > 0:
            fit_context(
                messages,
                openai_tools,
                context_window_tokens=options.context_window_tokens,
                reply_reserve_tokens=options.reply_reserve_tokens,
            )
        reply = await ctx.chat(messages, tools=openai_tools or None, **options.sampling)
        steps += 1
        messages.append({key: value for key, value in reply.message.items() if value is not None})
        if options.stop_on_unparsed_tool_call and reply.unparsed_tool_calls > 0:
            return AgentResult("completed", final_message=reply.text, error="unparsed tool call")
        if not reply.tool_calls:  # the final answer
            if terminal is not None:
                await ctx.call_tool(terminal.name, terminal_arguments(terminal, reply.text))
            return AgentResult("completed", final_message=reply.text)
        answers, finished = await answer_tool_calls(ctx, reply)
        messages.extend(answers)
        if finished is not None:
            return AgentResult("completed", final_message=finished.as_text())


__all__ = ["ReactOptions", "answer_tool_calls", "condense_messages", "fit_context", "openai_tool", "react"]
