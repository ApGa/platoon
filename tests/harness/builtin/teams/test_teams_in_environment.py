"""In-environment ``platoon-harness`` team sessions (RFC 0082 & RFC 0083).

Runs real ``platoon-harness`` 0.2 sessions inside a real :class:`~platoon.sandbox.ProcessProvider` task sandbox using
a read-only-style toolchain directory, verifying:

* load-time checks in ``check_entry`` for ``toolchain``, ``memory_mb``, ``placement`` and unmintable ``agents``;
* single-agent and multi-agent teams acting directly on the task sandbox's working directory via their own native
  tools (``ScriptedDriver``'s ``shell`` under ``Gateway.in_environment=True``);
* ``Gateway.environment_path`` ensuring model commands resolve binaries from the task image's ``PATH`` rather than
  the mounted toolchain's ``bin``;
* ``network: none`` sandboxes reaching Platoon's gateway over the forwarded Unix socket route;
* ``policy_only`` enforcement on both root and minted agents, zero secret leaks, and exact/eligible finalization
  with host-side grading and reward producers;
* loud refusals for missing toolchains and unreachable gateways.
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from platoon_harness import Session, Team
from platoon_harness.config import Secret, forms
from platoon_harness.drivers.levels import Conformance
from platoon_harness.drivers.wire import WireDriver
from platoon_harness.runtime.paths import HOME_VARIABLE, write_conformance
from platoon_harness.testing import ToolCall, check_driver
from teams_toys import journal, named, wire

from platoon.envs.service import Outcome, SessionNeeds, ToolResult, ToolSpec
from platoon.harness.builtin.platoon_harness.bridge import check_entry
from platoon.harness.builtin.platoon_harness.sandbox import (
    DEFAULT_SANDBOX_MEMORY_MB,
    TeamSandboxSetup,
    resolve_team_placement,
)
from platoon.harness.rollout import EmbeddedGateway, run_harness_rollout
from platoon.harness.runner import HarnessSetupError
from platoon.options import CheckContext
from platoon.sandbox.base import Sandbox, SandboxSpec
from platoon.sandbox.process import ProcessProvider
from platoon.sandbox.routes import GATEWAY
from platoon.task import Task
from platoon.testing import ScriptedPolicy, last_user_message, make_gateway, tool_call
from platoon.train.auto import harness_toolchains
from platoon.train.components import AgentTreeConfig, EnvironmentConfig, EnvironmentRoute
from platoon.train.config_defs import RolloutConfig

WIRED = Path(__file__).with_name("teams_wired.py").resolve()


class _SandboxTaskSession:
    """Minimal ``EnvSession`` backed by a real :class:`ProcessProvider` sandbox, graded by checking ``answer.txt``."""

    def __init__(
        self,
        task: Task,
        sandbox: Sandbox,
        *,
        expected: str,
        network_isolated: bool = False,
        host_loopback: bool = True,
    ) -> None:
        self.task = task
        self.instruction = task.goal
        self.sandbox: Sandbox | None = sandbox
        self.network_isolated = network_isolated
        self.host_loopback = host_loopback
        self._expected = expected

    async def tools(self) -> list[ToolSpec]:
        return []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> ToolResult:
        return ToolResult(output=f"unknown tool: {name}", is_error=True)

    async def grade(self) -> Outcome:
        assert self.sandbox is not None
        res = await self.sandbox.exec(["cat", "/app/answer.txt"], cwd="/", timeout_s=10.0)
        if res.exit_code != 0:
            return Outcome(status="scored", rewards={"reward": 0.0}, reason="missing answer.txt")
        content = res.stdout.strip()
        if content == self._expected:
            return Outcome(status="scored", rewards={"reward": 1.0}, reason="matched")
        return Outcome(status="scored", rewards={"reward": 0.0}, reason=f"got {content!r}, expected {self._expected!r}")

    async def fork(self, mode: str = "shared", *, task: Task | None = None) -> _SandboxTaskSession:
        return self

    async def close(self) -> None:
        if self.sandbox is not None:
            await self.sandbox.stop()


class _SandboxTaskService:
    """``EnvironmentService`` that opens a ``ProcessProvider`` sandbox with ``needs`` applied."""

    def __init__(
        self,
        root: Path,
        *,
        expected: str = "from-image",
        network: str = "host",
        env: dict[str, str] | None = None,
        drop_gateway_route: bool = False,
    ) -> None:
        self._provider = ProcessProvider(root=root)
        self._expected = expected
        self._network = network
        self._env = dict(env or {})
        self._drop_gateway_route = drop_gateway_route

    async def open(self, task: Task, *, rollout_id: str, needs: SessionNeeds | None = None) -> _SandboxTaskSession:
        spec = SandboxSpec(image="process-test", workdir="/app", network=self._network, env=self._env)
        if needs is not None:
            spec = needs.apply(spec)
        if self._drop_gateway_route:
            spec = SandboxSpec(
                image=spec.image,
                workdir=spec.workdir,
                network=spec.network,
                env=spec.env,
                mounts=spec.mounts,
                upstreams={},
                memory_mb=spec.memory_mb,
            )
        sandbox = await self._provider.start(spec)
        # Put an image-native marker-tool in /app/env-bin inside the sandbox so ProcessProvider doesn't remap /tmp.
        setup_tool = (
            'mkdir -p /app/env-bin && printf "#!/bin/sh\\necho from-image\\n" > /app/env-bin/marker-tool '
            "&& chmod +x /app/env-bin/marker-tool"
        )
        await sandbox.exec(["sh", "-c", setup_tool], cwd="/", timeout_s=10.0)
        return _SandboxTaskSession(
            task,
            sandbox,
            expected=self._expected,
            network_isolated=self._network == "none",
            host_loopback=True,
        )


def _make_toolchain(tmp_path: Path, conformance: Conformance | None = None) -> tuple[Path, Path]:
    """Build a test toolchain wrapping this venv's Python, plus a decoy ``marker-tool`` in ``bin/`` and an image
    ``env-bin/marker-tool`` so tests prove ``Gateway.environment_path`` resolves the image's binary."""

    toolchain = tmp_path / "toolchain"
    tc_bin = toolchain / "bin"
    tc_bin.mkdir(parents=True)

    py_wrapper = tc_bin / "python3"
    py_wrapper.write_text(f'#!/bin/sh\nexec {sys.executable!r} "$@"\n', encoding="utf-8")
    py_wrapper.chmod(0o755)

    decoy = tc_bin / "marker-tool"
    decoy.write_text("#!/bin/sh\necho from-toolchain\n", encoding="utf-8")
    decoy.chmod(0o755)

    env_bin = tmp_path / "env-bin"
    env_bin.mkdir(parents=True)
    real = env_bin / "marker-tool"
    real.write_text("#!/bin/sh\necho from-image\n", encoding="utf-8")
    real.chmod(0o755)

    if conformance is not None:
        write_conformance(toolchain, conformance)

    return toolchain, env_bin


@pytest.fixture(scope="module")
def wired_in_env(tmp_path_factory: pytest.TempPathFactory) -> Conformance:
    """Conformance result for ``teams_wired.py`` including ``own_tools_in_first_request_in_the_environment``."""

    folder = tmp_path_factory.mktemp("wired-in-env-checks")
    return asyncio.run(
        check_driver(
            lambda: WireDriver([sys.executable, str(WIRED)]),
            folder=folder,
            shell=lambda command: ToolCall(name="shell", arguments={"command": command}),
        )
    )


def _wire_command() -> dict[str, Any]:
    return wire()


def _check_ctx(environment: Any, phase: str = "train") -> CheckContext:
    return CheckContext(environment=environment, phase=phase, rollout=None)


# --- check_entry & placement validation ------------------------------------------------------------------------


def test_check_entry_validates_toolchain_memory_and_placement(tmp_path):
    team = named(Team.model_validate({"roles": {"worker": {"harness": "openhands", "approvals": "allow"}}}))

    def env(**overrides: Any) -> Any:
        base: dict[str, Any] = {
            "harness": "platoon-harness",
            "harness_options": {"team": team},
            "placement": "auto",
            "agents": AgentTreeConfig(),
            "credit": None,
            "reward_processor": None,
        }
        base.update(overrides)
        return SimpleNamespace(**base)

    # task_sandbox without toolchain is refused
    with pytest.raises(ValueError, match="harness_options.toolchain: placement task_sandbox needs a toolchain"):
        check_entry({}, _check_ctx(env(placement="task_sandbox")))

    # local with toolchain is refused
    with pytest.raises(ValueError, match="placement local runs on the rollout host"):
        check_entry({}, _check_ctx(env(placement="local", harness_options={"team": team, "toolchain": "/opt/tc"})))

    # invalid toolchain name is refused
    with pytest.raises(ValueError, match="harness_options.toolchain"):
        check_entry({}, _check_ctx(env(placement="task_sandbox", harness_options={"team": team, "toolchain": "a/b"})))

    # invalid memory_mb is refused
    with pytest.raises(ValueError, match="harness_options.memory_mb"):
        check_entry(
            {},
            _check_ctx(
                env(placement="task_sandbox", harness_options={"team": team, "toolchain": "/opt/tc", "memory_mb": 0})
            ),
        )
    with pytest.raises(ValueError, match="harness_options.memory_mb"):
        check_entry(
            {},
            _check_ctx(
                env(placement="task_sandbox", harness_options={"team": team, "toolchain": "/opt/tc", "memory_mb": True})
            ),
        )

    # unmintable agents setting under task_sandbox is refused
    with pytest.raises(ValueError, match="agents.fork: a team in a task sandbox mints its members"):
        check_entry(
            {},
            _check_ctx(
                env(
                    placement="task_sandbox",
                    harness_options={"team": team, "toolchain": "/opt/tc"},
                    agents=AgentTreeConfig(fork="copy"),
                )
            ),
        )

    # valid task_sandbox config passes
    check_entry(
        {},
        _check_ctx(
            env(
                placement="task_sandbox",
                harness_options={"team": team, "toolchain": "/opt/tc", "memory_mb": 4096},
            )
        ),
    )


def test_harness_toolchains_collects_named_platoon_harness_toolchain():
    envs = [
        EnvironmentConfig(
            name="in-sandbox",
            service="harbor",
            harness="platoon-harness",
            program="platoon-harness",
            placement="task_sandbox",
            harness_options={"team": "crew.toml", "toolchain": "ph-0.2"},
        ),
        EnvironmentConfig(
            name="abs-path",
            service="harbor",
            harness="platoon-harness",
            program="platoon-harness",
            placement="task_sandbox",
            harness_options={"team": "crew.toml", "toolchain": "/opt/ph"},
        ),
        EnvironmentConfig(
            name="local-ignored",
            service="harbor",
            harness="platoon-harness",
            program="platoon-harness",
            placement="local",
            harness_options={"team": "crew.toml", "toolchain": "should-ignore"},
        ),
    ]
    assert harness_toolchains(envs) == ["ph-0.2"]


def test_resolve_team_placement_rules():
    no_sandbox = SimpleNamespace(sandbox=None)
    with_sandbox = SimpleNamespace(sandbox=object())

    assert resolve_team_placement("auto", no_sandbox, has_toolchain=False) == "local"  # type: ignore[arg-type]
    assert resolve_team_placement("auto", with_sandbox, has_toolchain=False) == "local"  # type: ignore[arg-type]
    assert resolve_team_placement("auto", with_sandbox, has_toolchain=True) == "task_sandbox"  # type: ignore[arg-type]
    assert resolve_team_placement("local", with_sandbox, has_toolchain=True) == "local"  # type: ignore[arg-type]
    assert resolve_team_placement("task_sandbox", with_sandbox, has_toolchain=True) == "task_sandbox"  # type: ignore[arg-type]

    with pytest.raises(HarnessSetupError, match="needs an env session with a sandbox"):
        resolve_team_placement("task_sandbox", no_sandbox, has_toolchain=True)  # type: ignore[arg-type]
    with pytest.raises(HarnessSetupError, match="needs harness_options.toolchain"):
        resolve_team_placement("task_sandbox", with_sandbox, has_toolchain=False)  # type: ignore[arg-type]


# --- end-to-end in-environment sandbox tests -------------------------------------------------------------------


async def _run_sandbox_rollout(
    *,
    team: Team,
    policy: ScriptedPolicy,
    service: _SandboxTaskService,
    toolchain: Path,
    output_dir: Path,
    placement: str = "task_sandbox",
    rewards: dict[str, Any] | None = None,
    max_steps: int = 8,
) -> tuple[Any, Any]:
    gateway_core = make_gateway(policy)
    embedded = EmbeddedGateway(gateway_core)
    options: dict[str, Any] = {"team": named(team), "toolchain": str(toolchain)}
    if rewards:
        options["rewards"] = rewards
    route = EnvironmentRoute(
        name="sandbox-test",
        service="unused",
        harness="platoon-harness",
        harness_options=options,
        program="platoon-harness",
        placement=placement,  # type: ignore[arg-type]
    )
    task = route.attach(Task(id="sandbox-1", goal="Write the marker-tool output into answer.txt", max_steps=max_steps))
    config = RolloutConfig(output_dir=str(output_dir), max_steps=max_steps, return_dict=False, verbose=False)

    # Monkeypatch get_service so run_harness_rollout uses our in-test _SandboxTaskService instance.
    from platoon.harness import rollout as rollout_mod

    orig_get_service = rollout_mod.get_service
    rollout_mod.get_service = lambda name, **kwargs: service  # type: ignore[assignment]
    try:
        collection = await run_harness_rollout(task, config, gateway=embedded)
    finally:
        rollout_mod.get_service = orig_get_service
    return collection, gateway_core


def test_in_environment_team_uses_native_shell_and_image_path_on_network_none(
    tmp_path, monkeypatch, wired_in_env, gateway_agents
):
    """A team in a ``network: none`` task sandbox reaches Platoon's gateway over the Unix socket route, keeps its
    native ``shell`` tool (``Gateway.in_environment=True``), sees the image's ``PATH`` (``from-image``, NOT the
    toolchain's ``from-toolchain``), modifies ``/app/answer.txt`` so the grader scores 1.0, sets ``policy_only`` on
    the root, leaks no API key, and finalizes exact & eligible."""

    home = tmp_path / "platoon-harness-host"
    monkeypatch.setenv(HOME_VARIABLE, str(home))
    toolchain, _ = _make_toolchain(tmp_path, wired_in_env)
    image_path = f"/app/env-bin:{os.environ.get('PATH', '/usr/bin:/bin')}"

    team = Team.model_validate({"roles": {"worker": {"harness": _wire_command(), "approvals": "allow"}}})
    policy = ScriptedPolicy(
        [
            tool_call("shell", command="marker-tool > answer.txt"),
            "done",
        ]
    )
    service = _SandboxTaskService(
        tmp_path / "sandboxes",
        expected="from-image",
        network="none",
        env={"PATH": image_path},
    )

    collection, _ = asyncio.run(
        _run_sandbox_rollout(
            team=team,
            policy=policy,
            service=service,
            toolchain=toolchain,
            output_dir=tmp_path / "out",
        )
    )

    root = next(iter(collection.trajectories.values()))
    assert root.reward == 1.0
    assert root.misc["team"]["agent"] == "worker"
    assert len(root.steps) == 2

    # Verify the imported session record recorded in_environment=True and exact/eligible attribution.
    name = Path(root.misc["team"]["session"]).name
    held = asyncio.run(journal(name))
    assert held.eligibility["worker"].attribution == "exact"
    assert held.eligibility["worker"].verdict == "eligible"

    async def check_in_environment_recorded() -> bool:
        async with Session.attach(name) as session:
            async for event in session.events(streams=["agent/worker"]):
                if event.type == "agent.started":
                    return bool(event.data["verified"].get("in_environment"))
        return False

    assert asyncio.run(check_in_environment_recorded()) is True

    # Verify policy_only was enforced and no API key leaked into the imported session folder.
    assert len(gateway_agents) == 1
    assert all(agent.policy_only for agent in gateway_agents)
    secrets_to_check = [variant for agent in gateway_agents for variant in forms(Secret(agent.api_key))]
    session_folder = Path(root.misc["team"]["session"])
    for file in session_folder.rglob("*"):
        if file.is_file():
            raw = file.read_bytes()
            for secret in secrets_to_check:
                assert secret not in raw, f"secret leaked in {file}"


def test_in_environment_multi_agent_mints_children_and_runs_host_reward_producer(
    tmp_path, monkeypatch, wired_in_env, gateway_agents
):
    """A lead + worker team inside a task sandbox mints the spawned worker over HTTP (``POST /v1/platoon/agents``),
    both agents get ``policy_only=True`` and their own trajectories, the worker writes ``answer.txt`` with its native
    ``shell`` tool, and the host-side ``propagate`` producer credits the worker's span."""

    home = tmp_path / "platoon-harness-host"
    monkeypatch.setenv(HOME_VARIABLE, str(home))
    toolchain, _ = _make_toolchain(tmp_path, wired_in_env)
    image_path = f"/app/env-bin:{os.environ.get('PATH', '/usr/bin:/bin')}"

    team = Team.model_validate(
        {
            "roles": {
                "lead": {
                    "harness": _wire_command(),
                    "approvals": "allow",
                    "may_spawn": ["worker"],
                },
                "worker": {
                    "harness": _wire_command(),
                    "approvals": "allow",
                    "count": 0,
                    "stays": False,
                },
            },
            "topology": {
                "edges": {"lead": ["children"], "worker": ["parent"]},
                "limits": {"max_depth": 1},
            },
        }
    )

    # Order-independent policy: lead spawns w1, waits for w1's report, then finishes; w1 runs native shell & finishes.
    def script(prompt: str) -> Any:
        message = last_user_message(prompt)
        if "wrote answer.txt" in message:
            return "all done"
        if "exit 0" in message:
            return "wrote answer.txt"
        if "Run marker-tool and write answer.txt" in message:
            return tool_call("shell", command="marker-tool > answer.txt")
        if "w1" in message and "tool_response" in message:
            return "waiting for worker"
        if "Write the marker-tool output" in message:
            return tool_call("agent_spawn", name="w1", child_role="worker", goal="Run marker-tool and write answer.txt")
        raise AssertionError(f"unexpected message: {message!r}")

    policy = ScriptedPolicy(script)
    service = _SandboxTaskService(
        tmp_path / "sandboxes",
        expected="from-image",
        network="none",
        env={"PATH": image_path},
    )

    collection, _ = asyncio.run(
        _run_sandbox_rollout(
            team=team,
            policy=policy,
            service=service,
            toolchain=toolchain,
            output_dir=tmp_path / "out",
            rewards={"worker": {"producer": "platoon_harness.credit:propagate", "retained": 0.5}},
            max_steps=10,
        )
    )

    by_agent = {t.misc["team"]["agent"]: t for t in collection.trajectories.values()}
    assert set(by_agent) == {"lead", "w1"}
    assert by_agent["lead"].reward == 1.0
    assert by_agent["w1"].reward == pytest.approx(0.25)
    assert by_agent["w1"].misc["spans"]
    team_agents = [agent for agent in gateway_agents if agent.role != "judge"]
    assert len(team_agents) == 2
    assert all(agent.policy_only for agent in team_agents)

    name = Path(by_agent["lead"].misc["team"]["session"]).name
    held = asyncio.run(journal(name))
    assert held.eligibility["lead"].verdict == "eligible"
    assert held.eligibility["w1"].verdict == "eligible"


def test_in_environment_refuses_missing_toolchain_and_unreachable_gateway(tmp_path, monkeypatch, wired):
    home = tmp_path / "platoon-harness-host"
    monkeypatch.setenv(HOME_VARIABLE, str(home))
    team = Team.model_validate({"roles": {"worker": {"harness": _wire_command(), "approvals": "allow"}}})

    # Missing toolchain directory -> harness_setup infra outcome
    service = _SandboxTaskService(tmp_path / "sandboxes-1", expected="ok", network="host")
    collection, _ = asyncio.run(
        _run_sandbox_rollout(
            team=team,
            policy=ScriptedPolicy(["unused"]),
            service=service,
            toolchain=tmp_path / "does-not-exist",
            output_dir=tmp_path / "out-1",
        )
    )
    root = next(iter(collection.trajectories.values()))
    assert root.misc["outcome"]["status"] == "error"
    assert root.misc["outcome"]["failure_kind"] == "harness_setup"

    # network_isolated with no gateway route -> harness_setup infra outcome
    toolchain, _ = _make_toolchain(tmp_path, wired)
    isolated_service = _SandboxTaskService(
        tmp_path / "sandboxes-2", expected="ok", network="none", drop_gateway_route=True
    )
    collection2, _ = asyncio.run(
        _run_sandbox_rollout(
            team=team,
            policy=ScriptedPolicy(["unused"]),
            service=isolated_service,
            toolchain=toolchain,
            output_dir=tmp_path / "out-2",
        )
    )
    root2 = next(iter(collection2.trajectories.values()))
    assert root2.misc["outcome"]["status"] == "error"
    assert root2.misc["outcome"]["failure_kind"] == "harness_setup"
    assert "no network and no gateway route" in root2.misc["outcome"]["reason"]


def test_team_sandbox_setup_builds_needs_with_default_memory(tmp_path):
    toolchain, _ = _make_toolchain(tmp_path)
    route = EnvironmentRoute(
        name="t",
        service="harbor",
        harness="platoon-harness",
        program="platoon-harness",
        placement="task_sandbox",
        harness_options={"team": "crew.toml", "toolchain": str(toolchain)},
    )
    fake_service = _SandboxTaskService(tmp_path / "sb")
    fake_gateway = SimpleNamespace(serve_unix=lambda *a, **k: None)

    setup = asyncio.run(TeamSandboxSetup.prepare(route=route, service=fake_service, gateway=fake_gateway))  # type: ignore[arg-type]
    try:
        assert setup.error is None
        assert setup.needs is not None
        assert setup.needs.extra_memory_mb == DEFAULT_SANDBOX_MEMORY_MB
        assert GATEWAY in setup.needs.upstreams
        assert any(m.target == str(toolchain) and m.read_only for m in setup.needs.mounts)
    finally:
        setup.close()
