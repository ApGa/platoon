"""Tests for HarborEnvironmentService ``prompt_filter`` and ``agent_timeout_s`` override."""

from __future__ import annotations

from pathlib import Path

import pytest

from platoon.envs.harbor import HarborEnvironmentService
from platoon.sandbox.process import ProcessProvider


def _prefix_filter(prompt: str) -> str:
    return f"[PREFIX]\n{prompt}"


def _make_task(
    root: Path, name: str, *, instruction: str = "Solve the task.", agent_timeout: float | None = None
) -> Path:
    task_dir = root / name
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "instruction.md").write_text(instruction)
    (task_dir / "environment" / "Dockerfile").write_text("FROM scratch\n")
    (task_dir / "tests" / "test.sh").write_text("#!/bin/sh\necho 1 > /logs/verifier/reward.txt\n")
    timeout_block = f"\n[agent]\ntimeout_sec = {agent_timeout}\n" if agent_timeout is not None else ""
    (task_dir / "task.toml").write_text(f'version = "1.0"\n{timeout_block}')
    return task_dir


def test_harbor_agent_timeout_s_override_and_validation(tmp_path: Path):
    limited = _make_task(tmp_path, "limited", agent_timeout=300.0)
    unlimited = _make_task(tmp_path, "unlimited", agent_timeout=None)

    base = HarborEnvironmentService(task_dirs=[limited, unlimited], provider="process")
    assert base.agent_timeout_s("limited") == 300.0
    assert base.agent_timeout_s("unlimited") is None

    overridden = HarborEnvironmentService(task_dirs=[limited, unlimited], provider="process", agent_timeout_s=120.0)
    assert overridden.agent_timeout_s("limited") == 120.0
    assert overridden.agent_timeout_s("unlimited") == 120.0

    for bad in (0, -5.0, True, float("nan"), float("inf"), "120"):
        with pytest.raises(ValueError, match="agent_timeout_s"):
            HarborEnvironmentService(task_dirs=[limited], provider="process", agent_timeout_s=bad)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_harbor_prompt_filter_callable_and_ref(tmp_path: Path):
    task_dir = _make_task(tmp_path, "t1", instruction="Original prompt.")
    provider = ProcessProvider(root=tmp_path / "sandboxes")

    # Callable filter (via get_task -> open: filtered once, not twice)
    svc_callable = HarborEnvironmentService(
        task_dirs=[task_dir],
        provider=provider,
        default_image="local",
        prompt_filter=lambda text: f"{text}\nExtra rules.",
    )
    task = await svc_callable.get_task("t1")
    assert task.goal == "Original prompt.\nExtra rules."
    session = await svc_callable.open(task, rollout_id="r1")
    try:
        assert session.instruction == "Original prompt.\nExtra rules."
    finally:
        await session.close()

    # String module:attr filter (direct Task without goal -> filtered in session)
    from platoon.task import Task

    svc_ref = HarborEnvironmentService(
        task_dirs=[task_dir],
        provider=provider,
        default_image="local",
        prompt_filter=f"{__name__}:_prefix_filter",
    )
    session2 = await svc_ref.open(Task(id="t1"), rollout_id="r2")
    try:
        assert session2.instruction == "[PREFIX]\nOriginal prompt."
    finally:
        await session2.close()

    with pytest.raises(ValueError, match="prompt_filter"):
        HarborEnvironmentService(task_dirs=[task_dir], provider="process", prompt_filter=123)  # type: ignore[arg-type]
