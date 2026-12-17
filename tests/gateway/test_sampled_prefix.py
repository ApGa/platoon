"""Check byte equivalence and the exact prompt actually sent to the sampler."""

from types import SimpleNamespace
from typing import Any

import pytest
from tokenizers import Tokenizer, decoders, models

from platoon.gateway.core import ChatRequest
from platoon.gateway.sampled_prefix import reuse_prefix


@pytest.fixture
def bpe():
    tok = Tokenizer(models.BPE({"a": 0, "b": 1, "ab": 2, "c": 3, "x": 4, "Ã": 5, "Â": 6}, [("a", "b")]))
    tok.decoder = decoders.ByteLevel()
    tok.add_special_tokens(["<eos>", "abx"])
    return tok


def test_respects_identical_text_and_older_turns(bpe):
    assert bpe.token_to_id("<eos>") == 7
    old = [0, 1, 7, 0, 1, 7]
    new = [2, 7, 2, 7, 3, 4]
    assert reuse_prefix(bpe, 7, old, new) == [*old, 3, 4]
    assert new == [2, 7, 2, 7, 3, 4]
    # A changed earlier message, a missing EOS, or a different special token must force a reset.
    for prompt in ([3, 7, 2, 7, 3], [2, 3], [2, 7, 2, 3], [8, 7, 2, 7, 3]):
        assert reuse_prefix(bpe, 7, old, prompt) is prompt
    spelled = [0, 1, 4, 7, 3]
    assert reuse_prefix(bpe, 7, [8, 7], spelled) is spelled
    assert reuse_prefix(bpe, 7, [0, 1], new) is new


def test_equal_length_and_invalid_utf8(bpe):
    assert reuse_prefix(bpe, 7, [0, 1, 2, 7], [2, 0, 1, 7, 4]) == [0, 1, 2, 7, 4]
    assert bpe.decode([5]) == bpe.decode([6])
    assert reuse_prefix(bpe, 7, [5, 7], [6, 7, 3]) == [6, 7, 3]


def test_agent_scoping_and_completion_budget(bpe, gateway, monkeypatch):
    from tinker import ModelInput

    agent = gateway.open_agent(rollout_id="one", trajectory_id="t1", interactions={})
    other = gateway.open_agent(rollout_id="two", trajectory_id="t2", interactions={})
    monkeypatch.setattr(gateway.renderer, "reuse_sampled_prefix", True, raising=False)
    monkeypatch.setattr(gateway, "tokenizer", SimpleNamespace(backend_tokenizer=bpe, eos_token_id=7))
    current = [4, 2, 7, 3]
    monkeypatch.setattr(gateway, "render", lambda *args: ModelInput.from_ints(current))
    previous = SimpleNamespace(
        call_id="prev",
        prompt=ModelInput.from_ints([4]),
        tokens=[0, 1, 7],
        stop_reason="stop",
        parse_success=True,
        unparsed_tool_calls=0,
        recovered_tool_calls=0,
        model=gateway.model_name,
    )
    agent.calls.append(previous)
    req = ChatRequest.from_params([{"role": "user", "content": "test"}], {"max_tokens": 1024})

    def get(session, kind="policy"):
        return gateway.prepare_for_agent(session, req, kind=kind).prompt.to_ints()

    assert get(agent) == [4, 0, 1, 7, 3]
    assert get(other) == current
    assert get(agent, "aux") == current
    agent.call_kinds["prev"] = "aux"
    assert get(agent) == current
    agent.call_kinds["prev"] = "policy"
    agent.policy_calls_in_flight = 1
    assert get(agent) == current
    agent.policy_calls_in_flight = 0
    for field, value in (
        ("stop_reason", "length"),
        ("parse_success", False),
        ("unparsed_tool_calls", 1),
        ("recovered_tool_calls", 1),
        ("model", "other-model"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(previous, field, value)
            assert get(agent) == current
    assert get(agent) == [4, 0, 1, 7, 3]
    gateway.context_window_length = 1024 + len(current)
    assert get(agent) == current


@pytest.mark.asyncio
@pytest.mark.parametrize("http", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
async def test_recorded_prompt_matches_sampler_across_turns(http, enabled, bpe, sampler, monkeypatch, tmp_path):
    import aiohttp
    from gateway_fakes import Completion
    from transformers import PreTrainedTokenizerFast

    from platoon.gateway.core import ModelGateway
    from platoon.gateway.server import GatewayServer
    from platoon.train.tinker.renderers.chat_template import ChatTemplateRenderer

    # The sampler emits "a", "b", while applying the chat template returns a single "ab".
    tok: Any = PreTrainedTokenizerFast(tokenizer_object=bpe, eos_token="<eos>", name_or_path=str(tmp_path))
    tok.chat_template = (
        "{% for m in messages %}{% if m.role == 'assistant' %}x{% endif %}{{ m.content }}<eos>{% endfor %}x"
    )
    renderer = ChatTemplateRenderer(tok, tool_call_parser="none")
    assert renderer.reuse_sampled_prefix is False
    renderer.reuse_sampled_prefix = enabled
    sampler.script = [Completion("ab") for _ in range(3)]
    monkeypatch.setattr(sampler, "tokens", lambda _: [0, 1, 7])
    gateway = ModelGateway(sampler=sampler, renderer=renderer, tokenizer=tok, model_name="test")
    agent = gateway.open_agent(rollout_id="one", trajectory_id="t", interactions={})
    server = GatewayServer(gateway)
    if http:
        await server.start(host="127.0.0.1")
    history = [{"role": "user", "content": "c"}]
    try:
        for i in range(3):
            if http:
                async with aiohttp.ClientSession() as client:
                    async with client.post(
                        f"{server.base_url}/v1/chat/completions",
                        headers={"Authorization": f"Bearer {agent.api_key}"},
                        json={"model": "policy", "messages": history},
                    ) as response:
                        assert response.status == 200
                        message = (await response.json())["choices"][0]["message"]
            else:
                message = (await gateway.chat(agent, ChatRequest.from_params(history, {}))).message()
            assert message["content"] == "ab"
            call = agent.calls[-1]
            inputs = sampler.calls[-1]["prompt"].to_ints()
            assert agent.interactions[call.call_id].obs.to_ints() == inputs
            expected_turn = [0, 1, 7] if enabled else [2, 7]
            assert inputs == [3, 7, 4] + (expected_turn + [3, 7, 4]) * i
            assert bool(call.generation.get("reused_prefix_tokens")) == (enabled and i > 0)
            history.extend([message, {"role": "user", "content": "c"}])
    finally:
        if http:
            await server.stop()


def test_eval_model_bindings_strip_reuse_sampled_prefix():
    from types import SimpleNamespace

    from platoon.train.workflow.requests import _model_binding, _policy_bindings

    info = SimpleNamespace(
        model_name="test-model",
        renderer_name="chat_template",
        renderer_kwargs={"preserve_thinking": True, "reuse_sampled_prefix": True},
        llm=SimpleNamespace(model_name="test-model", version=3),
    )
    train_wf = SimpleNamespace(
        model_info=info,
        sampled_policies={"helper": info},
        _isolation="inprocess",
        _binding_path="",
        config=SimpleNamespace(),
        stats_scope="train",
    )
    eval_wf = SimpleNamespace(**{**train_wf.__dict__, "stats_scope": "eval"})

    assert _model_binding(train_wf, 3).renderer_kwargs["reuse_sampled_prefix"] is True
    assert _policy_bindings(train_wf)["helper"].renderer_kwargs["reuse_sampled_prefix"] is True

    eval_binding = _model_binding(eval_wf, 3)
    assert "reuse_sampled_prefix" not in eval_binding.renderer_kwargs
    assert eval_binding.renderer_kwargs["preserve_thinking"] is True
    assert "reuse_sampled_prefix" not in _policy_bindings(eval_wf)["helper"].renderer_kwargs
    assert info.renderer_kwargs["reuse_sampled_prefix"] is True
