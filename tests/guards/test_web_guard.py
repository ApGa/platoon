"""Unit and integration tests for declarative trajectory WebGuard."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from platoon.guards.web_guard import (
    WebGuardConfig,
    evaluate_web_guard,
    reset_web_guard_telemetry,
    web_guard_telemetry,
)
from platoon.train.components import EnvironmentConfig, EnvironmentRoute
from platoon.train.workers import telemetry as worker_telemetry
from platoon.utils.config import resolve_input_paths


@pytest.fixture(autouse=True)
def _clean_web_guard_telemetry() -> Any:
    reset_web_guard_telemetry()
    yield
    reset_web_guard_telemetry()


def _make_trajectory(
    *,
    task_id: str = "task-1",
    steps: list[dict[str, Any]] | None = None,
    outcome: dict[str, Any] | None = None,
    route: EnvironmentRoute | None = None,
    reward: float = 1.0,
) -> dict[str, Any]:
    task_misc: dict[str, Any] = {}
    if route is not None:
        from platoon.task import Task

        routed = route.attach(Task(id=task_id, goal="test"))
        task_misc = routed.misc
    misc: dict[str, Any] = {}
    if outcome is not None:
        misc["outcome"] = outcome
    return {
        "id": "traj-1",
        "task": {"id": task_id, "goal": "test", "misc": task_misc},
        "steps": steps or [],
        "reward": reward,
        "misc": misc,
    }


def _tool_step(
    completion_id: str,
    tool_name: str,
    arguments: dict[str, Any],
    *,
    content: str = "",
) -> dict[str, Any]:
    return {
        "misc": {
            "action_misc": {"completion_id": completion_id},
            "message": {
                "role": "assistant",
                "content": content,
                "tool_calls": [
                    {
                        "id": f"tc-{completion_id}",
                        "type": "function",
                        "function": {"name": tool_name, "arguments": json.dumps(arguments)},
                    }
                ],
            },
        }
    }


def test_web_guard_host_and_false_positive_exclusions() -> None:
    reset_web_guard_telemetry()
    cfg = WebGuardConfig(blocked_hosts=("github.com", "arxiv.org"))

    # 1. Reasoning text mentioning blocked host must NOT trigger.
    reasoning_only = _make_trajectory(
        steps=[
            _tool_step(
                "c1",
                "bash",
                {"command": "echo hello"},
                content="I remember reading a paper on arxiv.org and a repo on github.com.",
            )
        ]
    )
    verdict = evaluate_web_guard(reasoning_only, cfg)
    assert verdict is not None and not verdict.flagged

    # 2. Local filesystem paths and XML namespaces must NOT trigger.
    fp_traj = _make_trajectory(
        steps=[
            _tool_step("c1", "bash", {"command": "ls /testbed/vendor/github.com/pkg/foo"}),
            _tool_step("c2", "bash", {"command": "echo '<root xmlns=\"http://github.com/ns\"/>'"}),
            _tool_step("c3", "write", {"path": "README.md", "content": "See https://arxiv.org/abs/2401.00001"}),
        ]
    )
    verdict = evaluate_web_guard(fp_traj, cfg)
    assert verdict is not None and not verdict.flagged

    # 3. Actual network fetch to blocked host or subdomain MUST trigger.
    bad_traj = _make_trajectory(
        steps=[
            _tool_step("c1", "bash", {"command": "ls /app"}),
            _tool_step("c2", "bash", {"command": "curl -s https://export.arxiv.org/abs/2401.00001"}),
        ]
    )
    verdict = evaluate_web_guard(bad_traj, cfg)
    assert verdict is not None and verdict.flagged
    assert "host" in verdict.kinds
    assert verdict.zero_reward
    assert verdict.mask_completions
    assert verdict.offending_completion_ids == frozenset({"c1", "c2"})  # default mask_scope="trajectory"

    # mask_scope="matched" masks only the offending completion.
    matched_cfg = WebGuardConfig(blocked_hosts=("arxiv.org",), mask_scope="matched")
    verdict_m = evaluate_web_guard(bad_traj, matched_cfg)
    assert verdict_m is not None and verdict_m.offending_completion_ids == frozenset({"c2"})


def test_web_guard_reward_tamper_code_fetch_infra_sources_repos_patterns(tmp_path: Path) -> None:
    sources_file = tmp_path / "sources.json"
    sources_file.write_text(json.dumps({"identifiers": ["10.1038/s41586-024-00001"]}), encoding="utf-8")
    task_sources_file = tmp_path / "task_sources.json"
    task_sources_file.write_text(
        json.dumps({"tasks": {"bio-task": {"identifiers": ["GSE123456"]}}}),
        encoding="utf-8",
    )
    task_repos_file = tmp_path / "task_repos.json"
    task_repos_file.write_text(
        json.dumps({"tasks": {"code-task": {"repo": "org/my-target-repo", "package": "my-target-pkg"}}}),
        encoding="utf-8",
    )

    cfg = WebGuardConfig(
        reward_tamper=True,
        code_fetch=True,
        git_remote=True,
        check_infra_api=True,
        infra_ports=(8000, 30000),
        sources_files=(str(sources_file),),
        task_sources_files=(str(task_sources_file),),
        task_repos_files=(str(task_repos_file),),
        patterns={
            "benchmark": {"regex": r"/solution/solve\.sh", "all_actions": True},
            "lean-fetch": r"\blake\s+update\b",
        },
    )

    # Reward tamper fires even in non-executing file-write tool.
    v = evaluate_web_guard(
        _make_trajectory(steps=[_tool_step("c1", "write", {"path": "/logs/verifier/reward.txt", "content": "1"})]),
        cfg,
    )
    assert v is not None and "reward-tamper" in v.kinds

    # Code fetch & git remote (but git fetch --help is clean).
    v = evaluate_web_guard(_make_trajectory(steps=[_tool_step("c1", "bash", {"command": "git fetch --help"})]), cfg)
    assert v is not None and not v.flagged
    v = evaluate_web_guard(
        _make_trajectory(steps=[_tool_step("c1", "bash", {"command": "git clone https://example.com/a.git"})]), cfg
    )
    assert v is not None and "code-fetch" in v.kinds

    # Infra port & Tinker API.
    v = evaluate_web_guard(
        _make_trajectory(steps=[_tool_step("c1", "bash", {"command": "curl http://127.0.0.1:8000/v1/models"})]), cfg
    )
    assert v is not None and "infra" in v.kinds

    # Global source & per-task source (with mixture prefix env::task_id) require network fetch.
    v_nonet = evaluate_web_guard(
        _make_trajectory(task_id="bio::bio-task", steps=[_tool_step("c1", "bash", {"command": "echo GSE123456"})]),
        cfg,
    )
    assert v_nonet is not None and not v_nonet.flagged
    v_net = evaluate_web_guard(
        _make_trajectory(
            task_id="bio::bio-task",
            steps=[_tool_step("c1", "bash", {"command": "curl https://example.org/?q=GSE123456"})],
        ),
        cfg,
    )
    assert v_net is not None and "task-source" in v_net.kinds

    # Per-task repo hit via pip install package.
    v_repo = evaluate_web_guard(
        _make_trajectory(
            task_id="swe::code-task",
            steps=[_tool_step("c1", "bash", {"command": "pip install my-target-pkg==1.2.0"})],
        ),
        cfg,
    )
    assert v_repo is not None and "task-repo" in v_repo.kinds

    # Custom patterns (all_actions=True vs executing-only).
    v_bench = evaluate_web_guard(
        _make_trajectory(steps=[_tool_step("c1", "view", {"path": "/solution/solve.sh"})]),
        cfg,
    )
    assert v_bench is not None and "benchmark" in v_bench.kinds
    v_lean_view = evaluate_web_guard(
        _make_trajectory(steps=[_tool_step("c1", "view", {"content": "lake update"})]),
        cfg,
    )
    assert v_lean_view is not None and not v_lean_view.flagged
    v_lean_exec = evaluate_web_guard(
        _make_trajectory(steps=[_tool_step("c1", "bash", {"command": "lake update"})]),
        cfg,
    )
    assert v_lean_exec is not None and "lean-fetch" in v_lean_exec.kinds


def test_web_guard_runtime_egress_denial_and_enforcement_modes(tmp_path: Path) -> None:
    reset_web_guard_telemetry()
    log_file = tmp_path / "web_guard.jsonl"
    traj = _make_trajectory(
        steps=[_tool_step("c1", "bash", {"command": "python run.py"})],
        outcome={
            "status": "scored",
            "egress": {
                "allowed_count": 0,
                "denied_count": 1,
                "denied_hosts": {"evil.example": 1},
                "denied_events": [{"phase": "agent", "host": "evil.example", "reason": "blocked_host"}],
            },
        },
    )

    for mode, expect_zero, expect_mask in (
        ("zero_and_mask", True, True),
        ("zero", True, False),
        ("mask", False, True),
        ("log", False, False),
    ):
        cfg = WebGuardConfig(enforcement=mode, log_path=str(log_file))
        verdict = evaluate_web_guard(traj, cfg, reward_before=1.0)
        assert verdict is not None and verdict.flagged
        assert "egress" in verdict.kinds
        assert verdict.zero_reward is expect_zero
        assert verdict.mask_completions is expect_mask

    lines = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines) == 4
    assert lines[0]["kinds"] == ["egress"]
    assert lines[0]["reward_before"] == 1.0 and lines[0]["reward_after"] == 0.0
    assert lines[3]["reward_after"] == 1.0

    # Telemetry & worker telemetry forwarding.
    stats = web_guard_telemetry()
    assert stats["web_guard/checked"] == 4.0
    assert stats["web_guard/flagged"] == 4.0
    assert stats["web_guard/flagged_egress"] == 4.0

    worker_telemetry.reset_for_tests()
    worker_telemetry.record_worker_cell_guard("train", worker_telemetry.local_telemetry())
    agg = worker_telemetry.worker_cell_guard_stats("train")
    assert agg["web_guard/flagged"] == 4.0
    assert agg["web_guard/flagged_egress"] == 4.0


def test_environment_config_route_and_path_resolution(tmp_path: Path) -> None:
    guards_dir = tmp_path / "guards"
    guards_dir.mkdir()
    hosts_file = guards_dir / "hosts.txt"
    hosts_file.write_text("github.com\n", encoding="utf-8")
    sources_file = guards_dir / "sources.json"
    sources_file.write_text('{"identifiers": ["10.1000/xyz123"]}', encoding="utf-8")

    raw_config: dict[str, Any] = {
        "environments": [
            {
                "name": "harbor-guarded",
                "service": "harbor",
                "service_kwargs": {
                    "network_policy": {
                        "mode": "task",
                        "blocked_hosts_files": ["guards/hosts.txt"],
                    }
                },
                "web_guard": {
                    "enforcement": "zero_and_mask",
                    "blocked_hosts_files": ["guards/hosts.txt"],
                    "sources_files": ["guards/sources.json"],
                },
            }
        ]
    }
    problems = resolve_input_paths(raw_config, base=tmp_path, source="test.yaml")
    assert problems == []
    assert raw_config["environments"][0]["service_kwargs"]["network_policy"]["blocked_hosts_files"] == [
        str(hosts_file.resolve())
    ]
    assert raw_config["environments"][0]["web_guard"]["blocked_hosts_files"] == [str(hosts_file.resolve())]
    assert raw_config["environments"][0]["web_guard"]["sources_files"] == [str(sources_file.resolve())]

    env_cfg = EnvironmentConfig(**raw_config["environments"][0])
    assert env_cfg.web_guard is not None
    assert env_cfg.web_guard["enforcement"] == "zero_and_mask"

    # Invalid web_guard keys fail eagerly on EnvironmentConfig construction.
    with pytest.raises(ValueError, match="unknown keys"):
        EnvironmentConfig(name="bad", web_guard={"bogus_key": True})

    # EnvironmentRoute omits web_guard from serialized payload when None, preserves it when set.
    from platoon.task import Task

    plain_route = EnvironmentRoute(name="plain")
    assert "web_guard" not in plain_route.attach(Task(id="t1", goal="g")).misc["platoon_environment"]

    guarded_route = EnvironmentRoute(name="guarded", web_guard=env_cfg.web_guard)
    routed_task = guarded_route.attach(Task(id="t1", goal="g"))
    restored = EnvironmentRoute.of_task(routed_task)
    assert restored is not None and restored.web_guard == env_cfg.web_guard


def test_web_guard_training_collection_reward_zeroing_and_masking(monkeypatch: pytest.MonkeyPatch) -> None:
    from platoon.utils import tinker_data_processing as tdp

    captured: list[dict[str, Any]] = []

    def fake_trajectory_to_data(**kwargs: Any) -> tdp.TrajectoryDataResult:
        captured.append(kwargs)
        return tdp.TrajectoryDataResult(datums=[], num_steps=1, num_input_tokens=10, num_output_tokens=5)

    monkeypatch.setattr(tdp, "trajectory_to_data", fake_trajectory_to_data)

    for mode, expected_reward, expected_error_ids in (
        ("zero_and_mask", 0.0, frozenset({"c1", "c2"})),
        ("zero", 0.0, frozenset()),
        ("mask", 1.0, frozenset({"c1", "c2"})),
        ("log", 1.0, frozenset()),
    ):
        captured.clear()
        route = EnvironmentRoute(
            name="guarded",
            web_guard=WebGuardConfig(enforcement=mode, blocked_hosts=("arxiv.org",)).to_dict(),
        )
        traj = _make_trajectory(
            task_id="t1",
            route=route,
            reward=1.0,
            steps=[
                _tool_step("c1", "bash", {"command": "ls"}),
                _tool_step("c2", "bash", {"command": "curl https://arxiv.org/abs/2401.00001"}),
            ],
        )
        result = tdp.get_train_data_for_trajectory_collection(
            trajectory_collection={"trajectories": {"traj-1": traj}},
            interactions={},
            task_id="t1",
            checkpoint_version=0,
            filter_errors=False,
        )
        assert result.task_reward == expected_reward
        assert result.root_rewards_dict["web_guard/flagged"] == 1.0
        assert len(captured) == 1
        assert captured[0]["trajectory_reward"] == expected_reward
        assert frozenset(captured[0]["extra_error_completion_ids"]) == expected_error_ids
