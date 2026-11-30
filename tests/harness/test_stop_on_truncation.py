"""Tests for native ``stop_on_truncation`` across gateway, inline harnesses, and external TOML harnesses."""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import platoon as pt
from platoon.config_defs import RolloutConfig
from platoon.envs.service import EnvSession, Outcome, ToolResult, ToolSpec
from platoon.gateway import AgentSession, ModelGateway, TruncationStopError
from platoon.gateway.core import TRUNCATION_STOP_MISC_KEY, ChatRequest
from platoon.gateway.hosted import HostedGateway
from platoon.harness.agent import AgentContext, AgentResult
from platoon.harness.rollout import EmbeddedGateway, run_harness_rollout
from platoon.harness.runner import HarnessRunner
from platoon.task import Task
from platoon.testing import Completion, ScriptedPolicy, make_gateway
from platoon.train.components import EnvironmentRoute


class _CountingSession:
    """Minimal env session that tracks whether ``grade()`` or ``call_tool()`` was invoked."""

    def __init__(self, *, reward: float = 1.0) -> None:
        self.task = Task(id="trunc-task", goal="Solve it.")
        self.instruction = "Solve it."
        self.sandbox = None
        self.reward = reward
        self.grade_calls = 0
        self.tool_calls: list[str] = []

    async def list_tools(self) -> list[ToolSpec]:
        return [ToolSpec(name="ping", description="Ping tool", input_schema={"type": "object", "properties": {}})]

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        self.tool_calls.append(name)
        return ToolResult(content="pong")

    async def grade(self) -> Outcome:
        self.grade_calls += 1
        return Outcome(status="scored", rewards={"reward": self.reward})

    async def close(self) -> None:
        return None


class _CountingService:
    last_session: _CountingSession | None = None

    async def open(self, task: Task, *, rollout_id: str) -> EnvSession:
        session = _CountingSession()
        _CountingService.last_session = session
        return session  # type: ignore[return-value]


@pt.harness("truncation-test-inline", version="1")
async def _inline_two_turn(ctx: AgentContext) -> AgentResult:
    messages: list[dict[str, Any]] = [{"role": "user", "content": ctx.instruction}]
    for _ in range(4):
        reply = await ctx.chat(messages)
        messages.append(reply.message)
        if reply.message.get("content") == "DONE":
            return AgentResult("completed", final_message="DONE")
        await ctx.call_tool("ping", {})
        messages.append({"role": "user", "content": "next"})
    return AgentResult("limit")


def test_rollout_config_stop_on_truncation_defaults_true() -> None:
    assert RolloutConfig().stop_on_truncation is True


def test_inline_rollout_stops_on_truncation_with_zero_reward_and_skips_grading() -> None:
    gateway = make_gateway(
        ScriptedPolicy(
            [
                Completion("step 1", stop_reason="stop"),
                Completion("truncated step 2", stop_reason="length"),
                Completion("DONE", stop_reason="stop"),
            ]
        )
    )
    route = EnvironmentRoute(
        name="trunc-inline",
        service="test_stop_on_truncation:_CountingService",
        harness="truncation-test-inline@1",
    )
    task = route.attach(Task(id="t1", goal="Solve it."))
    sys.modules.setdefault("test_stop_on_truncation", sys.modules[__name__])

    collection = asyncio.run(
        run_harness_rollout(task, RolloutConfig(verbose=False), gateway=EmbeddedGateway(gateway))
    )
    session = _CountingService.last_session
    assert session is not None
    # Grader must NOT run when stopped on truncation; turn 2's tool call must NOT execute either.
    assert session.grade_calls == 0
    assert session.tool_calls == ["ping"]

    (traj,) = collection.trajectories.values()
    assert traj.reward == 0.0
    assert len(traj.steps) == 2
    assert traj.misc["outcome"] == {
        "status": "scored",
        "rewards": {"reward": 0.0},
        "reason": "truncation",
        "reward_key": None,
    }
    assert traj.misc[TRUNCATION_STOP_MISC_KEY]["stopped"] is True


def test_inline_rollout_continues_when_stop_on_truncation_disabled() -> None:
    gateway = make_gateway(
        ScriptedPolicy(
            [
                Completion("truncated step 1", stop_reason="length"),
                Completion("DONE", stop_reason="stop"),
            ]
        )
    )
    route = EnvironmentRoute(
        name="trunc-inline-off",
        service="test_stop_on_truncation:_CountingService",
        harness="truncation-test-inline@1",
    )
    task = route.attach(Task(id="t2", goal="Solve it."))
    sys.modules.setdefault("test_stop_on_truncation", sys.modules[__name__])

    collection = asyncio.run(
        run_harness_rollout(
            task,
            RolloutConfig(verbose=False, stop_on_truncation=False),
            gateway=EmbeddedGateway(gateway),
        )
    )
    session = _CountingService.last_session
    assert session is not None
    assert session.grade_calls == 1
    assert session.tool_calls == ["ping"]

    (traj,) = collection.trajectories.values()
    assert traj.reward == 1.0
    assert len(traj.steps) == 2
    assert TRUNCATION_STOP_MISC_KEY not in traj.misc


def test_external_toml_harness_killed_immediately_on_truncation_with_zero_reward(tmp_path: Path) -> None:
    """An external harness that would sleep/continue after a truncated reply is stopped immediately without grading."""
    gateway = make_gateway(
        ScriptedPolicy(
            [
                Completion("cut off mid-generation", stop_reason="length"),
                Completion("should never be sampled", stop_reason="stop"),
            ]
        )
    )
    driver = tmp_path / "driver.py"
    driver.write_text(
        "import json, os, time, urllib.request\n"
        "url = os.environ['BASE_URL'].rstrip('/') + '/v1/chat/completions'\n"
        "req = urllib.request.Request(\n"
        "    url,\n"
        "    data=json.dumps({'model': 'policy', 'messages': [{'role': 'user', 'content': 'hi'}]}).encode(),\n"
        "    headers={'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ['API_KEY']},\n"
        ")\n"
        "urllib.request.urlopen(req, timeout=10).read()\n"
        "time.sleep(60)\n"
    )
    spec_path = tmp_path / "trunc-external.toml"
    spec_path.write_text(
        'name = "trunc-external"\n'
        'version = "1"\n'
        'dialect = "openai_chat"\n'
        "[launch]\n"
        f'argv = ["{sys.executable}", "{driver}"]\n'
        'env = { BASE_URL = "{base_url}", API_KEY = "{api_key}" }\n'
    )
    route = EnvironmentRoute(
        name="trunc-external",
        service="test_stop_on_truncation:_CountingService",
        harness=str(spec_path),
        placement="local",
    )
    task = route.attach(Task(id="t3", goal="Solve it."))
    sys.modules.setdefault("test_stop_on_truncation", sys.modules[__name__])

    runner = HarnessRunner(logs_dir=tmp_path / "logs", state_root=tmp_path / "state", kill_grace_s=0.5)
    t0 = time.monotonic()
    collection = asyncio.run(
        run_harness_rollout(
            task,
            RolloutConfig(verbose=False, timeout=60, output_dir=str(tmp_path / "out")),
            gateway=EmbeddedGateway(gateway),
            runner=runner,
        )
    )
    elapsed = time.monotonic() - t0
    assert elapsed < 10.0, f"expected immediate stop on truncation, took {elapsed:.2f}s"

    session = _CountingService.last_session
    assert session is not None
    assert session.grade_calls == 0

    (traj,) = collection.trajectories.values()
    assert traj.reward == 0.0
    assert len(traj.steps) == 1
    assert traj.misc["outcome"] == {
        "status": "scored",
        "rewards": {"reward": 0.0},
        "reason": "truncation",
        "reward_key": None,
    }
    assert traj.misc[TRUNCATION_STOP_MISC_KEY]["stopped"] is True
    assert traj.misc["harness"]["timed_out"] is False


def test_gateway_refuses_follow_up_policy_call_after_truncation_without_gateway_error() -> None:
    gateway: ModelGateway = make_gateway(
        ScriptedPolicy(
            [
                Completion("cut off", stop_reason="length"),
                Completion("never sampled", stop_reason="stop"),
            ]
        )
    )
    agent: AgentSession = gateway.open_agent(rollout_id="r1", trajectory_id="tr1", interactions={})
    agent.stop_on_truncation = True
    ev = agent.ensure_stop_event()
    assert not ev.is_set()

    req = ChatRequest.from_params([{"role": "user", "content": "hi"}], {})
    resp = asyncio.run(gateway.chat(agent, req, kind="policy"))
    assert resp.stop_reason == "length"
    assert agent.truncation_stopped is True
    assert ev.is_set()

    with pytest.raises(TruncationStopError):
        asyncio.run(gateway.chat(agent, req, kind="policy"))
    assert agent.gateway_errors == 0
    assert len(agent.calls) == 1


def test_hosted_gateway_admit_refuses_policy_call_after_truncation() -> None:
    hosted = HostedGateway(
        SimpleNamespace(base_url="http://127.0.0.1:9/v1", max_concurrent_requests=None),  # type: ignore[arg-type]
        model_name="dummy",
    )
    agent = hosted.open_agent(rollout_id="r2", trajectory_id="tr2", interactions={})
    agent.stop_on_truncation = True
    agent.truncation_stopped = True
    with pytest.raises(TruncationStopError):
        hosted._admit(agent, "policy")
    # Non-policy calls (aux) are still admitted if needed.
    hosted._admit(agent, "aux")
