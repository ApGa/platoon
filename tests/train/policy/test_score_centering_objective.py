"""Tests for ``score_centering`` policy-gradient objective metadata and training metrics."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import tinker
import torch

from platoon.train.objectives.api import (
    objective_is_zero_for_zero_advantages,
    objective_requires_ephemeral_sampler_state,
)
from platoon.train.objectives.policy_gradient import compute_training_metrics


def _make_datum_and_output(
    sample_logprobs: list[float],
    train_logprobs: list[float],
    mask: list[float],
    server_metrics: dict[str, float] | None = None,
) -> tuple[list[tinker.Datum], tinker.ForwardBackwardOutput]:
    n = len(sample_logprobs)
    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints(list(range(1, n + 1))),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_torch(torch.arange(2, n + 2, dtype=torch.int64)),
            "logprobs": tinker.TensorData.from_torch(torch.tensor(sample_logprobs, dtype=torch.float32)),
            "advantages": tinker.TensorData.from_torch(torch.ones(n, dtype=torch.float32)),
            "mask": tinker.TensorData.from_torch(torch.tensor(mask, dtype=torch.float32)),
        },
    )
    output: tinker.ForwardBackwardOutput = SimpleNamespace(  # type: ignore[assignment]
        loss_fn_outputs=[{"logprobs": tinker.TensorData.from_torch(torch.tensor(train_logprobs, dtype=torch.float32))}],
        metrics=server_metrics or {},
    )
    return [datum], output


def test_score_centering_is_zero_for_zero_advantages():
    assert objective_is_zero_for_zero_advantages("score_centering", None) is True
    assert (
        objective_is_zero_for_zero_advantages(
            "score_centering",
            {"score_centering_is": "tis", "tis_clip": 2.0, "alpha": 1.0},
        )
        is True
    )
    assert (
        objective_is_zero_for_zero_advantages(
            "score_centering",
            {"score_centering_is": "mis", "mis_low": 0.5, "mis_high": 5.0},
        )
        is True
    )
    assert objective_is_zero_for_zero_advantages("score_centering", {"unexpected_key": 1.0}) is False


def test_score_centering_requires_ephemeral_sampler_state():
    assert objective_requires_ephemeral_sampler_state("score_centering") is True
    for loss_fn in ("cispo", "ppo", "importance_sampling", "cross_entropy"):
        assert objective_requires_ephemeral_sampler_state(loss_fn) is False


def test_compute_training_metrics_score_centering_tis_clipping_and_server_metrics():
    # Action ratios = exp(train - sample): [exp(0)=1.0, exp(1.0)=2.718>2.0, exp(-1.0)=0.368]
    datums, fb_out = _make_datum_and_output(
        sample_logprobs=[-1.0, -1.0, -1.0, -1.0],
        train_logprobs=[-1.0, -1.0, 0.0, -2.0],
        mask=[0.0, 1.0, 1.0, 1.0],
        server_metrics={
            "sc_correction": -0.125,
            "sc_train_head_mass": 0.91,
            "train_rollout_topk_hit_rate": 1.0,
            "sc_bad_nan": float("nan"),
            "ignored_key": 99.0,
        },
    )
    metrics = compute_training_metrics(
        datums=datums,
        forward_backward_result=fb_out,
        loss_fn="score_centering",
        loss_fn_config={"score_centering_is": "tis", "tis_clip": 2.0},
    )
    assert metrics["optim/clip_frac_low"] == pytest.approx(0.0)
    assert metrics["optim/clip_frac_high"] == pytest.approx(1.0 / 3.0)
    assert metrics["optim/clip_frac_total"] == pytest.approx(1.0 / 3.0)
    assert metrics["optim/sc_correction"] == pytest.approx(-0.125)
    assert metrics["optim/sc_train_head_mass"] == pytest.approx(0.91)
    assert metrics["optim/train_rollout_topk_hit_rate"] == pytest.approx(1.0)
    assert "optim/sc_bad_nan" not in metrics
    assert "optim/ignored_key" not in metrics


def test_compute_training_metrics_score_centering_mis_clipping():
    # Action ratios: [exp(0)=1.0, exp(2.0)=7.389>5.0, exp(-1.0)=0.368<0.5]
    datums, fb_out = _make_datum_and_output(
        sample_logprobs=[-1.0, -1.0, -1.0],
        train_logprobs=[-1.0, 1.0, -2.0],
        mask=[1.0, 1.0, 1.0],
    )
    metrics = compute_training_metrics(
        datums=datums,
        forward_backward_result=fb_out,
        loss_fn="score_centering",
        loss_fn_config={"score_centering_is": "mis", "mis_low": 0.5, "mis_high": 5.0},
    )
    assert metrics["optim/clip_frac_low"] == pytest.approx(1.0 / 3.0)
    assert metrics["optim/clip_frac_high"] == pytest.approx(1.0 / 3.0)
    assert metrics["optim/clip_frac_total"] == pytest.approx(2.0 / 3.0)
