"""Run a ``platoon-harness`` team session inside a task sandbox (RFC 0082 & RFC 0083).

Before the env session opens, :class:`TeamSandboxSetup` prepares :class:`~platoon.envs.service.SessionNeeds`:
the gateway's Unix socket as an upstream (so ``network: none`` sandboxes reach Platoon's gateway via
:mod:`platoon.sandbox.routes`), the read-only toolchain mount holding ``platoon-harness`` 0.2+ and the team's
harnesses (plus any build-time conformance results in ``<toolchain>/conformance``), and ``extra_memory_mb``.

At rollout time, :func:`run_in_sandbox` stages :mod:`.sandbox_runner` and a secret-free config JSON inside the
sandbox via :meth:`~platoon.sandbox.base.Sandbox.upload`, runs the session under ``{toolchain}/bin/python3 -I`` via
pure POSIX ``/bin/sh`` (requiring neither ``bash`` nor ``tar`` in the task image) with ``Gateway.in_environment=True``
and ``Gateway.environment_path`` set to the image's original ``PATH``, kills any leftover agent processes on exit, and
safely imports the session archive back into ``PLATOON_HARNESS_HOME`` on the host for grading, reward producers and
finalization.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import os
import posixpath
import shutil
import tarfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import platoon as pt
from platoon.envs.service import EnvironmentService, EnvSession, SessionNeeds, takes_needs
from platoon.harness.runner import (
    _KILL_MARKED_SCRIPT,
    AGENT_MARKER_ENV,
    LOOPBACK_HOSTS,
    OUTPUT_TAIL_CHARS,
    SANDBOX_STATE_ROOT,
    HarnessSetupError,
    Placement,
    PlacementMode,
)
from platoon.harness.toolchains import PreparedToolchain, ToolchainError, is_named
from platoon.harness.toolchains import prepare as prepare_toolchain
from platoon.sandbox.base import Mount, Sandbox
from platoon.sandbox.routes import GATEWAY
from platoon.utils import scratch

from .authority import normalize

if TYPE_CHECKING:
    from platoon.train.components import EnvironmentRoute

    from .bridge import Bridge

logger = logging.getLogger(__name__)

# Environment variable carrying the root agent's API key into sandbox_runner.py (never written to files or argv).
API_KEY_ENV = "PLATOON_HARNESS_API_KEY"

# Default memory headroom added to the task sandbox for the team runtime and its harnesses, matching openhands.toml.
DEFAULT_SANDBOX_MEMORY_MB = 2048
# Pure POSIX sh launcher: captures the task image's PATH before prepending the toolchain's bin, requiring no bash.
_LAUNCH_SCRIPT = (
    'env_path="$PATH"\n'
    'export PLATOON_HARNESS_ENVIRONMENT_PATH="$env_path"\n'
    'export PATH="$1/bin:$PATH"\n'
    'exec "$1/bin/python3" -I "$2/sandbox_runner.py" --config "$2/config.json" --toolchain "$1"\n'
)
_RUNNER_PATH = Path(__file__).with_name("sandbox_runner.py")


class SandboxSessionRefusal(RuntimeError):
    """A sandboxed ``platoon-harness`` session refused to start."""


def resolve_team_placement(requested: PlacementMode, session: EnvSession, *, has_toolchain: bool) -> Placement:
    """Where a ``platoon-harness`` team runs: inside ``session.sandbox`` when requested (or under ``auto`` when a
    sandbox and ``harness_options.toolchain`` are both present), otherwise locally on the rollout host."""

    if requested == "local":
        return "local"
    if requested == "task_sandbox":
        if session.sandbox is None:
            raise HarnessSetupError("placement task_sandbox needs an env session with a sandbox")
        if not has_toolchain:
            raise HarnessSetupError("placement task_sandbox needs harness_options.toolchain")
        return "task_sandbox"
    return "task_sandbox" if session.sandbox is not None and has_toolchain else "local"


@dataclass
class TeamSandboxSetup:
    """What a sandboxed ``platoon-harness`` rollout prepares before its env session opens."""

    needs: SessionNeeds | None = None
    socket_dir: Path | None = None
    toolchain: PreparedToolchain | None = None
    toolchain_path: str | None = None
    toolchain_source: Path | None = None
    error: str | None = None

    @property
    def socket_path(self) -> str | None:
        from platoon.gateway.server import SOCKET_NAME

        return None if self.socket_dir is None else str(self.socket_dir / SOCKET_NAME)

    @classmethod
    async def prepare(cls, *, route: EnvironmentRoute, service: EnvironmentService, gateway: Any) -> TeamSandboxSetup:
        """Stage or validate ``harness_options.toolchain`` and build :class:`SessionNeeds` for a sandboxed team."""

        setup = cls()
        if route.placement == "local":
            return setup
        toolchain = route.harness_options.get("toolchain")
        if not isinstance(toolchain, str) or not toolchain:
            return setup

        mounts: list[Mount] = []
        if is_named(toolchain):
            try:
                setup.toolchain = await asyncio.to_thread(prepare_toolchain, toolchain)
                setup.toolchain_path = setup.toolchain.sandbox_path
                setup.toolchain_source = setup.toolchain.staged
                mounts.append(setup.toolchain.mount())
            except ToolchainError as exc:
                setup.error = f"harness platoon-harness: {exc}"
        else:
            source = Path(toolchain)
            if not source.is_dir():
                setup.error = f"harness platoon-harness: toolchain directory does not exist: {toolchain}"
            else:
                setup.toolchain_path = toolchain
                setup.toolchain_source = source
                mounts.append(Mount(source=toolchain, target=toolchain, read_only=True))

        upstreams: dict[str, str] = {}
        if callable(getattr(gateway, "serve_unix", None)) and takes_needs(service):
            from platoon.gateway.server import socket_directory

            setup.socket_dir = socket_directory()
            upstreams[GATEWAY] = f"unix://{setup.socket_path}"

        memory_mb = route.harness_options.get("memory_mb", DEFAULT_SANDBOX_MEMORY_MB)
        extra_memory_mb = memory_mb if isinstance(memory_mb, int) and not isinstance(memory_mb, bool) else 0
        setup.needs = SessionNeeds(upstreams=upstreams, mounts=tuple(mounts), extra_memory_mb=extra_memory_mb)
        return setup

    def close(self) -> None:
        if self.socket_dir is not None:
            shutil.rmtree(self.socket_dir, ignore_errors=True)


async def run_in_sandbox(
    ctx: pt.AgentContext,
    bridge: Bridge,
    *,
    entry: str | None,
    setup: TeamSandboxSetup,
    timeout_s: float | None,
    kill_grace_s: float = 5.0,
) -> pt.AgentResult:
    """Run ``bridge``'s team session inside ``ctx.session.sandbox`` and import its session record onto the host."""

    try:
        if setup.error is not None:
            raise HarnessSetupError(setup.error)
        sandbox = ctx.session.sandbox
        if sandbox is None or setup.toolchain_path is None:
            raise HarnessSetupError("in-environment team requires a task sandbox and harness_options.toolchain")

        origin = await _sandbox_origin(ctx, sandbox)
        state_dir = posixpath.join(SANDBOX_STATE_ROOT, ctx.agent_id)
        runner_path = posixpath.join(state_dir, "sandbox_runner.py")
        config_path = posixpath.join(state_dir, "config.json")
        archive_path = posixpath.join(state_dir, "session.tar")
        result_path = posixpath.join(state_dir, "result.json")

        mkdir = await sandbox.exec(["sh", "-c", 'mkdir -p "$1"', "sh", state_dir], cwd="/", timeout_s=60.0)
        if mkdir.exit_code != 0:
            raise HarnessSetupError(
                f"failed to create sandbox state directory {state_dir}: {(mkdir.stderr or mkdir.stdout).strip()}"
            )

        config = {
            "team_json": bridge.team.model_dump_json(),
            "instruction": ctx.instruction,
            "session_name": bridge.name,
            "root_agent_id": ctx.agent_id,
            "origin": origin,
            "model": ctx.endpoint.model,
            "tools": None,
            "compaction_headers": dict(ctx.endpoint.headers("aux")),
            "entry": entry,
        }
        await sandbox.upload(_RUNNER_PATH, runner_path)
        await _upload_text(sandbox, config_path, json.dumps(config))
    except HarnessSetupError as exc:
        bridge.refusal = exc
        return pt.AgentResult("error", error=str(exc))

    marker = f"{ctx.agent_id}-{uuid.uuid4().hex[:12]}"
    env: dict[str, str] = {
        API_KEY_ENV: ctx.endpoint.api_key,
        AGENT_MARKER_ENV: marker,
        "NO_PROXY": LOOPBACK_HOSTS,
        "no_proxy": LOOPBACK_HOSTS,
        "LITELLM_LOCAL_MODEL_COST_MAP": "True",
    }
    if setup.toolchain_source is not None and (setup.toolchain_source / "share" / "tiktoken").is_dir():
        env["TIKTOKEN_CACHE_DIR"] = posixpath.join(setup.toolchain_path, "share/tiktoken")

    command = ["sh", "-c", _LAUNCH_SCRIPT, "sh", setup.toolchain_path, state_dir]
    try:
        exec_result = await sandbox.exec(command, env=env, timeout_s=timeout_s)
    finally:
        with contextlib.suppress(Exception):
            await _kill_marked(sandbox, marker, kill_grace_s=kill_grace_s)

    if await _import_session(sandbox, archive_path, bridge.name):
        bridge.session_imported = True

    if exec_result.timed_out:
        return pt.AgentResult("timeout", error="platoon-harness sandbox session timed out")

    payload = await _read_result(sandbox, result_path)
    if payload is None:
        detail = (exec_result.stderr or exec_result.stdout or "")[-OUTPUT_TAIL_CHARS:].strip()
        suffix = f": {detail}" if detail else ""
        return pt.AgentResult("error", error=f"sandboxed platoon-harness exited {exec_result.exit_code}{suffix}")

    if payload.get("refusal") is not None:
        bridge.refusal = SandboxSessionRefusal(str(payload["refusal"]))
        return pt.AgentResult("error", error=str(payload.get("error") or payload["refusal"]))

    status = payload.get("status")
    if status not in ("completed", "cancelled", "timeout", "error", "limit"):
        status = "error"
    return pt.AgentResult(
        cast(pt.AgentStatus, status),
        final_message=payload.get("final_message"),
        error=payload.get("error"),
    )


async def _sandbox_origin(ctx: pt.AgentContext, sandbox: Sandbox) -> str:
    """The gateway origin reachable from inside ``sandbox``, verifying network reachability."""

    route = sandbox.routes.get(GATEWAY)
    if route is not None:
        await sandbox.ensure_routes()
        return route.rstrip("/")
    if getattr(ctx.session, "network_isolated", False):
        raise HarnessSetupError(
            "the task sandbox has no network and no gateway route, so a sandboxed platoon-harness team cannot reach "
            "the model gateway; use placement: local, give the task a network, or use a service that routes the gateway"
        )
    if not getattr(ctx.session, "host_loopback", True):
        raise HarnessSetupError(
            "the task sandbox does not share this host's network and has no gateway route, so a sandboxed "
            "platoon-harness team cannot reach the model gateway; use placement: local or a routed sandbox provider"
        )
    origin, _ = normalize(ctx.endpoint.base_url, ctx.endpoint.api_key, "the root's endpoint")
    return origin


async def _upload_text(sandbox: Sandbox, dst: str, content: str) -> None:
    with scratch.named_temporary_file("w", encoding="utf-8", suffix=".platoon", delete=False) as handle:
        handle.write(content)
        temp_path = handle.name
    try:
        await sandbox.upload(temp_path, dst)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(temp_path)


async def _kill_marked(sandbox: Sandbox, marker: str, *, kill_grace_s: float) -> None:
    """Kill any leftover processes in ``sandbox`` carrying ``AGENT_MARKER_ENV=<marker>``, sparing route forwarders."""

    grace = str(max(1, int(kill_grace_s)))
    await sandbox.exec(
        ["sh", "-c", _KILL_MARKED_SCRIPT, "sh", f"{AGENT_MARKER_ENV}={marker}", grace],
        cwd="/",
        timeout_s=max(10.0, kill_grace_s + 10.0),
    )


async def _read_result(sandbox: Sandbox, path: str) -> dict[str, Any] | None:
    result = await sandbox.exec(["cat", path], cwd="/", timeout_s=60.0)
    if result.exit_code != 0:
        return None
    try:
        data = json.loads(result.stdout)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


async def _import_session(sandbox: Sandbox, archive_path: str, name: str) -> bool:
    """Download ``archive_path`` from ``sandbox`` and safely extract regular files into ``PLATOON_HARNESS_HOME``."""

    temp_dir = Path(scratch.mkdtemp("platoon-harness-import-"))
    local_archive = temp_dir / "session.tar"
    try:
        try:
            await sandbox.download(archive_path, local_archive)
        except Exception:
            return False
        if not local_archive.is_file() or local_archive.stat().st_size == 0:
            return False
        await asyncio.to_thread(_extract_session_archive, local_archive, name)
        return True
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def _extract_session_archive(archive: Path, name: str) -> None:
    """Extract only safe regular files and directories into ``<PLATOON_HARNESS_HOME>/sessions/<name>``."""

    from platoon_harness.runtime.paths import find_root, sessions_of

    root = find_root(writing=True)
    sessions = sessions_of(root)
    sessions.mkdir(mode=0o700, parents=True, exist_ok=True)
    target = (sessions / name).resolve()
    sessions_resolved = sessions.resolve()
    if not target.is_relative_to(sessions_resolved) or target == sessions_resolved:
        raise ValueError(f"invalid session name: {name!r}")
    staging = sessions / f".import-{name}-{uuid.uuid4().hex[:8]}"
    staging.mkdir(mode=0o700, parents=True, exist_ok=False)
    staging_resolved = staging.resolve()
    try:
        with tarfile.open(archive, mode="r:*") as tar:
            for member in tar.getmembers():
                if not (member.isreg() or member.isdir()):
                    continue
                rel = Path(member.name)
                if rel.is_absolute() or ".." in rel.parts:
                    continue
                dest = (staging_resolved / rel).resolve()
                if not dest.is_relative_to(staging_resolved):
                    continue
                if member.isdir():
                    dest.mkdir(parents=True, exist_ok=True)
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    extracted = tar.extractfile(member)
                    if extracted is not None:
                        with extracted, dest.open("wb") as out:
                            shutil.copyfileobj(extracted, out)
        if target.exists():
            shutil.rmtree(target)
        staging.rename(target)
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
