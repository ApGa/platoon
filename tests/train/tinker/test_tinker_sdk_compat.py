"""Tests for modern Tinker SDK / tinker-cookbook compatibility (ParseTermination, tml_v0/effort, int64 error mask)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import tinker
import torch

from platoon.gateway.core import ModelGateway, RenderRequest, _is_parse_success, to_cookbook_messages
from platoon.testing import sample_response
from platoon.utils import tinker_data_processing as tdp
from platoon.utils.trajectory_error_filtering import ERROR_ACTION_MASK_KEY


def test_is_parse_success_handles_bool_and_parse_termination():
    assert _is_parse_success(True) is True
    assert _is_parse_success(False) is False

    # Mimic tinker-cookbook>=0.4 ParseTermination(StrEnum) where bool("malformed") is True!
    class _FakeTermination(str):
        def __new__(cls, value: str, clean: bool):
            obj = super().__new__(cls, value)
            obj._clean = clean
            return obj

        @property
        def is_clean(self) -> bool:
            return self._clean

    stop_seq = _FakeTermination("stop_sequence", True)
    malformed = _FakeTermination("malformed", False)
    assert bool(malformed) is True
    assert _is_parse_success(stop_seq) is True
    assert _is_parse_success(malformed) is False

    # Also test real tinker_cookbook.renderers.ParseTermination when installed.
    import tinker_cookbook.renderers as renderers_mod

    if hasattr(renderers_mod, "ParseTermination"):
        pt = renderers_mod.ParseTermination
        assert _is_parse_success(pt.STOP_SEQUENCE) is True
        assert _is_parse_success(pt.EOS) is True
        assert _is_parse_success(pt.MALFORMED) is False


def test_to_cookbook_messages_folds_reasoning_content_into_thinking_part():
    messages = [
        {"role": "user", "content": "Solve x + 1 = 2"},
        {"role": "assistant", "reasoning_content": "Subtract 1.", "content": "x = 1"},
        {
            "role": "assistant",
            "reasoning_content": "Check list content.",
            "content": [{"type": "text", "text": "Confirmed."}],
        },
        {
            "role": "assistant",
            "reasoning_content": "Should not duplicate.",
            "content": [{"type": "thinking", "thinking": "Already there."}, {"type": "text", "text": "Done."}],
        },
        {"role": "assistant", "reasoning_content": "Only thought.", "content": None},
    ]
    out = to_cookbook_messages(messages)
    assert out[1]["content"] == [
        {"type": "thinking", "thinking": "Subtract 1."},
        {"type": "text", "text": "x = 1"},
    ]
    assert out[2]["content"] == [
        {"type": "thinking", "thinking": "Check list content."},
        {"type": "text", "text": "Confirmed."},
    ]
    assert out[3]["content"] == [
        {"type": "thinking", "thinking": "Already there."},
        {"type": "text", "text": "Done."},
    ]
    assert out[4]["content"] == [{"type": "thinking", "thinking": "Only thought."}]


def test_gateway_applies_default_render_kwargs_and_decodes_without_batch_decode():
    recorded_kwargs: list[dict] = []

    class _EffortRenderer:
        _platoon_default_render_kwargs = {"effort": 0.7}

        def build_generation_prompt(self, messages, role="assistant", prefill=None, effort=0.9):
            recorded_kwargs.append({"effort": effort})
            return tinker.ModelInput.from_ints([10, 20])

        def parse_response(self, response):
            return {"role": "assistant", "content": "ok"}, True

        def get_stop_sequences(self):
            return [99]

    class _NoBatchDecodeTokenizer:
        def decode(self, ids):
            return f"tok{ids[0]}"

    class _Sampler:
        async def sample_async(self, *, prompt, sampling_params, num_samples):
            return sample_response([1, 2])

    gw = ModelGateway(
        sampler=_Sampler(),
        renderer=_EffortRenderer(),
        tokenizer=_NoBatchDecodeTokenizer(),
        model_name="thinkingmachines/Inkling-2-Mini",
    )
    gw.render([{"role": "user", "content": "hi"}], RenderRequest())
    gw.render([{"role": "user", "content": "hi"}], RenderRequest(render_kwargs={"effort": 0.25}))
    assert recorded_kwargs == [{"effort": 0.7}, {"effort": 0.25}]
    assert gw.decode_tokens([3, 4]) == ["tok3", "tok4"]


def test_proxy_build_renderer_maps_effort_kwarg_and_validates(monkeypatch):
    from platoon.train.tinker import proxy as proxy_mod

    class _EffortRenderer:
        def build_generation_prompt(self, messages, role="assistant", prefill=None, effort=0.9):
            return tinker.ModelInput.from_ints([1])

        def _renderer_for_effort(self, effort: float):
            if not (0.0 <= effort <= 1.0):
                raise ValueError(f"effort must be in [0, 1], got {effort}")
            return self

    fake_tok = SimpleNamespace(tml_tokenizer=object())
    monkeypatch.setattr(proxy_mod, "get_tokenizer", lambda name: fake_tok)
    monkeypatch.setattr(proxy_mod, "get_renderer", lambda name, tok, **kw: _EffortRenderer())

    tok, renderer = proxy_mod._build_renderer(
        "thinkingmachines/Inkling-2-Mini",
        "tml_v0",
        renderer_kwargs={"effort": 0.7},
    )
    assert tok is fake_tok
    assert getattr(renderer, "_platoon_default_render_kwargs", None) == {"effort": 0.7}

    with pytest.raises(ValueError, match="effort"):
        proxy_mod._build_renderer(
            "thinkingmachines/Inkling-2-Mini",
            "tml_v0",
            renderer_kwargs={"effort": 1.5},
        )


def test_error_action_mask_uses_int64_for_tinker_tensor_data():
    acc = tdp.SequenceAccumulator(
        full_sequence=[1, 2, 3, 4],
        sampled_logprobs=[0.0, 0.0, -0.5, -0.5],
        advantages=[0.0, 0.0, 1.0, 1.0],
        mask=[0.0, 0.0, 1.0, 1.0],
        error_action_mask=[False, False, True, False],
    )
    datum = tdp.make_datum_from_accumulator(acc, checkpoint_version=0)
    td = datum.loss_fn_inputs[ERROR_ACTION_MASK_KEY]
    assert isinstance(td, tinker.TensorData)
    tensor = td.to_torch()
    assert tensor.dtype == torch.int64
    assert tensor.bool().tolist() == [False, True, False]
