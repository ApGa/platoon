"""Tests for ``credit: maxrl`` (Maximum Likelihood RL credit estimator)."""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
import tinker
import torch
import yaml

from platoon.extensions import run_components
from platoon.task import Task
from platoon.testing import check_credit_estimator
from platoon.train.config_defs import PlatoonTinkerRLTrainerConfig, WorkflowConfig
from platoon.train.credit.api import CreditGroup, CreditSetup, PolicyView
from platoon.train.credit.maxrl import MaxRL, MaxRLOptions, maxrl_scale
from platoon.train.credit.registry import BUILTIN_CREDIT_ESTIMATORS
from platoon.train.policy.spec import MAIN
from platoon.train.workflow.crediting import member_rollout
from platoon.utils.config import ConfigError, resolve_config
from platoon.utils.stats_tracker import DeferredStats, StatsTracker
from platoon.utils.tinker_data_processing import TrajectoryCollectionResult

HERE = __name__
_SETUP = CreditSetup(name="test", entry="default", settings=WorkflowConfig(), policies=(MAIN,))


def tasks(config: Any, split: str, *, count: int = 4) -> list[dict[str, Any]]:
    return [{"task_id": f"t{i}"} for i in range(count)]


async def rollout(task: Any, rollout_config: Any) -> dict:
    raise AssertionError("not run")


def get_task(task_id: str) -> Task:
    return Task(id=task_id)


def _make_member_result(reward: float, *, valid: bool = True) -> TrajectoryCollectionResult:
    datum = tinker.Datum(
        model_input=tinker.ModelInput.from_ints([1, 2, 3, 4]),
        loss_fn_inputs={
            "target_tokens": tinker.TensorData.from_torch(torch.tensor([2, 3, 4, 5], dtype=torch.int64)),
            "logprobs": tinker.TensorData.from_torch(torch.tensor([-0.5, -0.5, -0.5, -0.5], dtype=torch.float32)),
            "advantages": tinker.TensorData.from_torch(torch.tensor([0.0, 0.0, reward, reward], dtype=torch.float32)),
            "mask": tinker.TensorData.from_torch(torch.tensor([0.0, 0.0, 1.0, 1.0], dtype=torch.float32)),
        },
    )
    return TrajectoryCollectionResult(
        datums=[datum],
        trajectory_stats={},
        root_rewards_dict={"reward": reward},
        task_reward=reward,
        task_reward_valid=valid,
    )


def _group(rewards: list[tuple[float, bool]], *, leave_one_out: bool = False) -> CreditGroup:
    results = [_make_member_result(reward, valid=valid) for reward, valid in rewards]
    return CreditGroup(
        task_id="task-1",
        label=None,
        entry="default",
        settings=WorkflowConfig(leave_one_out_baseline=leave_one_out),
        members=[member_rollout(idx, res, MAIN, tagged=False) for idx, res in enumerate(results)],
        policies={MAIN: PolicyView(MAIN)},
        versions={MAIN: 0},
        stats=DeferredStats(),
    )


def _action_advantages(group: CreditGroup) -> list[float]:
    return [float(member.samples[0].advantages[member.samples[0].mask > 0][0]) for member in group.members]


def _recorded(stats: DeferredStats) -> dict[str, Any]:
    tracker = StatsTracker()
    stats.record(tracker)
    return tracker.export()


def test_maxrl_is_registered_and_passes_conformance():
    assert "maxrl" in BUILTIN_CREDIT_ESTIMATORS
    check_credit_estimator("maxrl")
    check_credit_estimator("maxrl", options={"min_mean": 0.1, "leave_one_out": True})
    check_credit_estimator("maxrl", options={"min_mean": 0.25, "leave_one_out": False})


def test_maxrl_scale_formula_and_edge_cases():
    assert maxrl_scale([]) == 1.0
    assert maxrl_scale([0.0, 0.0, 0.0]) == 1.0
    assert maxrl_scale([-0.5, -0.25]) == 1.0
    assert maxrl_scale([1.0, 0.0, 0.0, 0.0], min_mean=0.05) == pytest.approx(4.0)
    assert maxrl_scale([0.01, 0.0, 0.0, 0.0], min_mean=0.05) == pytest.approx(20.0)
    assert maxrl_scale([1.0, 1.0], min_mean=0.05) == pytest.approx(1.0)


@pytest.mark.parametrize("bad_min_mean", [0.0, -0.1, float("nan"), float("inf"), True, "0.05"])
def test_maxrl_options_reject_invalid_min_mean(bad_min_mean):
    with pytest.raises(ValueError, match="min_mean"):
        MaxRLOptions(min_mean=bad_min_mean)  # type: ignore[arg-type]


def test_maxrl_options_reject_non_bool_leave_one_out():
    with pytest.raises(ValueError, match="leave_one_out"):
        MaxRLOptions(leave_one_out="yes")  # type: ignore[arg-type]


def test_maxrl_assign_binary_rewards_group_mean_and_loo():
    # Binary 1/4 pass rate: mean=0.25, scale=4.0
    # Group mean baseline: centered=[0.75, -0.25, -0.25, -0.25] -> scaled=[3.0, -1.0, -1.0, -1.0]
    group = _group([(1.0, True), (0.0, True), (0.0, True), (0.0, True)], leave_one_out=False)
    asyncio.run(MaxRL(_SETUP, MaxRLOptions(min_mean=0.05)).assign(group))
    assert _action_advantages(group) == pytest.approx([3.0, -1.0, -1.0, -1.0])
    # Non-action tokens stay zero.
    for member in group.members:
        sample = member.samples[0]
        assert torch.all(sample.advantages[sample.mask == 0] == 0.0)
    metrics = _recorded(group.stats)
    assert metrics["credit/maxrl/scale_avg"] == pytest.approx(4.0)
    assert metrics["credit/baseline/avg"] == pytest.approx(0.25)

    # Leave-one-out override on options: centered=[1.0, -1/3, -1/3, -1/3] -> scaled=[4.0, -4/3, -4/3, -4/3]
    group_loo = _group([(1.0, True), (0.0, True), (0.0, True), (0.0, True)], leave_one_out=False)
    asyncio.run(MaxRL(_SETUP, MaxRLOptions(min_mean=0.05, leave_one_out=True)).assign(group_loo))
    assert _action_advantages(group_loo) == pytest.approx([4.0, -4.0 / 3.0, -4.0 / 3.0, -4.0 / 3.0])


def test_maxrl_assign_clamps_small_positive_mean_and_skips_scaling_non_positive():
    # Mean is 0.01 < min_mean=0.05 -> scale = 1 / 0.05 = 20.0
    small_group = _group([(0.04, True), (0.0, True), (0.0, True), (0.0, True)])
    asyncio.run(MaxRL(_SETUP, MaxRLOptions(min_mean=0.05)).assign(small_group))
    assert _action_advantages(small_group) == pytest.approx([0.6, -0.2, -0.2, -0.2])
    assert _recorded(small_group.stats)["credit/maxrl/scale_avg"] == pytest.approx(20.0)

    # Non-positive mean -> unscaled (scale=1.0), all-zero advantages stay zero.
    zero_group = _group([(0.0, True), (0.0, True)])
    asyncio.run(MaxRL(_SETUP, MaxRLOptions(min_mean=0.05)).assign(zero_group))
    assert _action_advantages(zero_group) == pytest.approx([0.0, 0.0])
    assert _recorded(zero_group.stats)["credit/maxrl/scale_avg"] == pytest.approx(1.0)


def test_maxrl_config_resolution(tmp_path: Path):
    cfg_path = tmp_path / "train.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "train": {"model_name": "m", "renderer_name": "r", "batch_size": 2, "max_training_steps": 2},
                "eval": {"every": 0},
                "watchdog": {"enabled": False},
                "log_path": str(tmp_path / "logs"),
                "environments": [
                    {
                        "name": "env",
                        "dataset_loader": f"{HERE}:tasks",
                        "rollout": f"{HERE}:rollout",
                        "task_loader": f"{HERE}:get_task",
                        "credit": "maxrl",
                        "credit_options": {"min_mean": 0.1, "leave_one_out": True},
                    }
                ],
            }
        )
    )
    from fakes.launch import built_workflows

    config = resolve_config(cfg_path, [], PlatoonTinkerRLTrainerConfig).config
    [record] = [r for r in run_components(config) if r["kind"] == "credit"]
    assert record["resolved"] == "platoon.train.credit.maxrl:MaxRL"
    assert record["options"]["env"] == {"min_mean": 0.1, "leave_one_out": True}
    train, _ = built_workflows(config)
    estimator = train.entry_credit["env"]
    assert isinstance(estimator, MaxRL)
    assert estimator.options == MaxRLOptions(min_mean=0.1, leave_one_out=True)

    # Bad option rejected at validation time.
    bad_path = tmp_path / "bad.yaml"
    bad_path.write_text(cfg_path.read_text().replace("min_mean: 0.1", "min_mean: 0.0"))
    bad_config = resolve_config(bad_path, [], PlatoonTinkerRLTrainerConfig).config
    with pytest.raises(ConfigError):
        run_components(bad_config)
