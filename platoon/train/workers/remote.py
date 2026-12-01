"""Multi-node rollout worker transport, endpoint specs, and client pool.

A training run can distribute ``rollout_isolation: process`` workers across multiple hosts by starting
:mod:`platoon.train.workers.daemon` (``platoon worker-daemon``) on each worker host and listing the endpoints in
``train.workflow_config.worker_nodes`` or ``PLATOON_WORKER_NODES`` (comma-separated).

Endpoint syntax::

    local                       # run workers locally on the trainer host
    local?slots=64              # local host capped at 64 concurrent workers
    10.0.0.2:19100              # remote daemon on 10.0.0.2:19100
    tcp://10.0.0.2:19100?slots=256
    [::1]:19100?slots=128

Each remote daemon wraps a local :class:`~platoon.train.workers.supervisor.RolloutWorkerSupervisor`, so every node
keeps its own fork server, node-local scratch/IPC files, ``pidfd`` process-group reaping, and co-located sandbox
provider (e.g. gVisor / Singularity / Docker).

Wire framing is length-prefixed binary over TCP: ``!II`` (``header_len``, ``payload_len``), followed by a UTF-8 JSON
header and raw binary payload bytes (typically pickle protocol 5 for ``RolloutWorkerRequest`` and ``WorkerOutcome``).
An optional shared secret in ``PLATOON_WORKER_TOKEN`` is checked in constant time on every RPC.
"""

from __future__ import annotations

import asyncio
import contextlib
import hmac
import json
import logging
import os
import pickle
import socket
import struct
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qs, urlsplit

from platoon.train.workers.outcomes import WorkerOutcome

if TYPE_CHECKING:
    from platoon.train.startup import WorkerPreload
    from platoon.train.workers.protocol import RolloutWorkerRequest

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_DAEMON_PORT",
    "WORKER_NODES_ENV",
    "WORKER_TOKEN_ENV",
    "RemoteLaunchError",
    "RemoteWorkerPool",
    "WorkerNodeSpec",
    "enable_tcp_keepalive",
    "forwarded_trainer_env",
    "merge_daemon_env",
    "parse_worker_node",
    "parse_worker_nodes",
    "read_frame",
    "reap_on_remote_nodes",
    "resolve_worker_nodes",
    "signal_remote_nodes_sync",
    "stage_toolchains_on_remote_nodes",
    "verify_token",
    "worker_token",
    "write_frame",
]

WORKER_NODES_ENV = "PLATOON_WORKER_NODES"
WORKER_TOKEN_ENV = "PLATOON_WORKER_TOKEN"
DEFAULT_DAEMON_PORT = 19100

_FRAME_STRUCT = struct.Struct("!II")
_MAX_HEADER_BYTES = 1 * 1024 * 1024
_MAX_PAYLOAD_BYTES = 512 * 1024 * 1024

#: Environment variables that belong to the host where a process runs and must never be overwritten by the trainer.
_NODE_LOCAL_ENV_KEYS = frozenset(
    {
        "TMPDIR",
        "TEMP",
        "TMP",
        "PLATOON_NODE_SCRATCH",
        "APPTAINER_TMPDIR",
        "SINGULARITY_TMPDIR",
        "XDG_RUNTIME_DIR",
        "XDG_CACHE_HOME",
        "DBUS_SESSION_BUS_ADDRESS",
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "HOSTNAME",
        "HOST",
        "PWD",
        "OLDPWD",
        "SHLVL",
        "_",
        "VIRTUAL_ENV",
        WORKER_NODES_ENV,
        WORKER_TOKEN_ENV,
    }
)
_NODE_LOCAL_ENV_PREFIXES = ("SLURM_", "SRUN_", "PMIX_", "PMI_", "OMPI_", "PBS_", "LSB_")


class RemoteLaunchError(RuntimeError):
    """Pre-launch failure on a remote worker node (safe to retry on another node)."""


@dataclass(frozen=True)
class WorkerNodeSpec:
    """One parsed worker target: either ``"local"`` or a remote ``(host, port)`` daemon."""

    raw: str
    is_local: bool
    host: str = ""
    port: int = 0
    slots: int | None = None

    @property
    def label(self) -> str:
        base = "local" if self.is_local else f"{self.host}:{self.port}"
        return f"{base}?slots={self.slots}" if self.slots is not None else base


def parse_worker_node(spec: str) -> WorkerNodeSpec:
    """Parse one worker node spec (``local[?slots=N]`` or ``[tcp://]host:port[?slots=N]``)."""

    text = spec.strip()
    if not text:
        raise ValueError("worker node spec must not be empty")
    raw = text

    query = ""
    if "?" in text:
        text, query = text.split("?", 1)

    slots: int | None = None
    if query:
        params = parse_qs(query, keep_blank_values=True)
        unknown = set(params) - {"slots"}
        if unknown:
            raise ValueError(f"unknown worker node parameter(s) {sorted(unknown)} in {raw!r}; supported: slots")
        if "slots" in params:
            val = params["slots"][-1]
            try:
                slots = int(val)
            except ValueError as exc:
                raise ValueError(f"worker node slots must be a positive integer in {raw!r}, got {val!r}") from exc
            if slots < 1:
                raise ValueError(f"worker node slots must be >= 1 in {raw!r}, got {slots}")

    if text.lower() == "local":
        return WorkerNodeSpec(raw=raw, is_local=True, host="local", port=0, slots=slots)

    target = text if "://" in text else f"tcp://{text}"
    parsed = urlsplit(target)
    if parsed.scheme not in ("tcp", "http"):
        raise ValueError(
            f"unsupported worker node scheme {parsed.scheme!r} in {raw!r}; use host:port or tcp://host:port"
        )
    if not parsed.hostname:
        raise ValueError(f"worker node spec {raw!r} is missing a host")
    try:
        port = parsed.port
    except ValueError as exc:
        raise ValueError(f"invalid port in worker node spec {raw!r}: {exc}") from exc
    if port is None or not (1 <= port <= 65535):
        raise ValueError(f"worker node spec {raw!r} must include a valid port (1..65535)")
    return WorkerNodeSpec(raw=raw, is_local=False, host=parsed.hostname, port=port, slots=slots)


def parse_worker_nodes(entries: Sequence[str] | str | None) -> list[WorkerNodeSpec]:
    """Parse a sequence or comma/whitespace-separated string of worker node specs."""

    if not entries:
        return []
    if isinstance(entries, str):
        tokens = [tok.strip() for chunk in entries.split(",") for tok in chunk.split() if tok.strip()]
    else:
        tokens = [str(item).strip() for item in entries if str(item).strip()]
    deduped: dict[tuple[bool, str, int], WorkerNodeSpec] = {}
    for tok in tokens:
        spec = parse_worker_node(tok)
        deduped[(spec.is_local, spec.host, spec.port)] = spec
    return list(deduped.values())


def resolve_worker_nodes(configured: Sequence[str] | None = None) -> list[WorkerNodeSpec]:
    """Effective worker nodes: ``configured`` when non-empty, else ``PLATOON_WORKER_NODES``."""

    if configured:
        return parse_worker_nodes(configured)
    env_val = os.environ.get(WORKER_NODES_ENV, "").strip()
    if not env_val:
        return []
    return parse_worker_nodes(env_val)


def worker_token() -> str:
    """Optional shared secret from ``PLATOON_WORKER_TOKEN``."""

    return os.environ.get(WORKER_TOKEN_ENV, "")


def verify_token(provided: str | None, expected: str) -> bool:
    """Constant-time token check; always True when ``expected`` is empty."""

    if not expected:
        return True
    if not isinstance(provided, str):
        return False
    return hmac.compare_digest(provided, expected)


def _is_node_local_env(key: str) -> bool:
    return key in _NODE_LOCAL_ENV_KEYS or key.startswith(_NODE_LOCAL_ENV_PREFIXES)


def forwarded_trainer_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """Trainer environment variables safe to forward to remote worker daemons."""

    source = os.environ if env is None else env
    return {k: v for k, v in source.items() if not _is_node_local_env(k)}


def merge_daemon_env(daemon_base: Mapping[str, str], trainer_env: Mapping[str, str] | None) -> dict[str, str]:
    """Merge forwarded trainer environment under daemon's node-local keys (combining ``PYTHONPATH``)."""

    merged = dict(daemon_base)
    if not trainer_env:
        return merged
    daemon_py = merged.get("PYTHONPATH", "")
    for key, value in trainer_env.items():
        if _is_node_local_env(key):
            continue
        if key == "PYTHONPATH":
            parts = [p for p in value.split(os.pathsep) if p]
            for extra in daemon_py.split(os.pathsep):
                if extra and extra not in parts:
                    parts.append(extra)
            merged["PYTHONPATH"] = os.pathsep.join(parts)
        else:
            merged[key] = value
    return merged


def enable_tcp_keepalive(writer: asyncio.StreamWriter) -> None:
    """Enable TCP_NODELAY and TCP keepalive so dead peers are detected promptly."""

    sock = writer.get_extra_info("socket")
    if sock is None:
        return
    with contextlib.suppress(OSError):
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    with contextlib.suppress(OSError):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
    for opt_name, val in (("TCP_KEEPIDLE", 30), ("TCP_KEEPINTVL", 10), ("TCP_KEEPCNT", 3)):
        opt = getattr(socket, opt_name, None)
        if opt is not None:
            with contextlib.suppress(OSError):
                sock.setsockopt(socket.IPPROTO_TCP, opt, val)


async def write_frame(writer: asyncio.StreamWriter, header: Mapping[str, Any], payload: bytes = b"") -> None:
    """Write one length-prefixed JSON-header + binary-payload frame."""

    header_bytes = json.dumps(dict(header), separators=(",", ":")).encode("utf-8")
    if len(header_bytes) > _MAX_HEADER_BYTES:
        raise ValueError(f"RPC frame header too large: {len(header_bytes)} bytes")
    if len(payload) > _MAX_PAYLOAD_BYTES:
        raise ValueError(f"RPC frame payload too large: {len(payload)} bytes")
    writer.write(_FRAME_STRUCT.pack(len(header_bytes), len(payload)))
    writer.write(header_bytes)
    if payload:
        writer.write(payload)
    await writer.drain()


async def read_frame(reader: asyncio.StreamReader) -> tuple[dict[str, Any], bytes]:
    """Read one length-prefixed frame; raises ``EOFError`` when the peer closes cleanly."""

    try:
        prefix = await reader.readexactly(_FRAME_STRUCT.size)
    except asyncio.IncompleteReadError as exc:
        if not exc.partial:
            raise EOFError("peer closed connection") from exc
        raise ConnectionError("truncated RPC frame header") from exc
    header_len, payload_len = _FRAME_STRUCT.unpack(prefix)
    if header_len > _MAX_HEADER_BYTES:
        raise ConnectionError(f"RPC header exceeds limit ({header_len} > {_MAX_HEADER_BYTES})")
    if payload_len > _MAX_PAYLOAD_BYTES:
        raise ConnectionError(f"RPC payload exceeds limit ({payload_len} > {_MAX_PAYLOAD_BYTES})")
    try:
        header_bytes = await reader.readexactly(header_len)
        payload = await reader.readexactly(payload_len) if payload_len else b""
    except asyncio.IncompleteReadError as exc:
        raise ConnectionError("truncated RPC frame body") from exc
    header = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(header, dict):
        raise ConnectionError("RPC frame header must be a JSON object")
    return header, payload


def _close_writer_quietly(writer: asyncio.StreamWriter | None) -> None:
    if writer is None:
        return
    with contextlib.suppress(Exception):
        writer.close()


async def _rpc_once(
    spec: WorkerNodeSpec,
    header: Mapping[str, Any],
    payload: bytes = b"",
    *,
    token: str = "",
    connect_timeout: float = 10.0,
    read_timeout: float = 30.0,
) -> tuple[dict[str, Any], bytes]:
    """One short request-response RPC to a remote worker daemon."""

    reader, writer = await asyncio.wait_for(asyncio.open_connection(spec.host, spec.port), timeout=connect_timeout)
    try:
        enable_tcp_keepalive(writer)
        wire_header = dict(header)
        if token:
            wire_header["token"] = token
        await asyncio.wait_for(write_frame(writer, wire_header, payload), timeout=connect_timeout)
        return await asyncio.wait_for(read_frame(reader), timeout=read_timeout)
    finally:
        _close_writer_quietly(writer)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(writer.wait_closed(), timeout=1.0)


# --------------------------------------------------------------------------
# Standalone cluster helpers (startup staging, reaping, emergency signal)
# --------------------------------------------------------------------------


async def stage_toolchains_on_remote_nodes(
    nodes: Sequence[WorkerNodeSpec],
    toolchains: Sequence[str],
    *,
    timeout_s: float = 600.0,
    token: str | None = None,
) -> dict[str, str]:
    """Ask every remote worker daemon to pre-stage ``toolchains`` into its node-local scratch in parallel.

    Returns ``{node_label: "ok" | "error: ..."}``. Never raises on individual node failures.
    """

    remotes = [n for n in nodes if not n.is_local]
    if not remotes or not toolchains:
        return {}
    auth = worker_token() if token is None else token
    env_delta = forwarded_trainer_env()

    async def _one(spec: WorkerNodeSpec) -> tuple[str, str]:
        try:
            resp, _ = await _rpc_once(
                spec,
                {"op": "stage_toolchains", "toolchains": list(toolchains), "env_delta": env_delta},
                token=auth,
                connect_timeout=15.0,
                read_timeout=timeout_s,
            )
            if resp.get("ok"):
                return spec.label, "ok"
            return spec.label, f"error: {resp.get('error', 'unknown')}"
        except Exception as exc:  # noqa: BLE001
            return spec.label, f"error: {exc}"

    results = await asyncio.gather(*(_one(spec) for spec in remotes))
    return dict(results)


async def reap_on_remote_nodes(
    nodes: Sequence[WorkerNodeSpec],
    run_dir: str,
    providers: Sequence[tuple[str, Mapping[str, Any]]],
    label: Mapping[str, str],
    *,
    workers: bool = False,
    timeout_s: float = 120.0,
    token: str | None = None,
) -> dict[str, int]:
    """Ask every reachable remote worker daemon to reap leftover workers/sandboxes for ``label`` in parallel."""

    remotes = [n for n in nodes if not n.is_local]
    if not remotes:
        return {}
    auth = worker_token() if token is None else token
    env_delta = forwarded_trainer_env()

    async def _one(spec: WorkerNodeSpec) -> tuple[str, int]:
        try:
            resp, _ = await _rpc_once(
                spec,
                {
                    "op": "reap",
                    "run_dir": str(run_dir),
                    "providers": [[p, dict(opts)] for p, opts in providers],
                    "label": dict(label),
                    "workers": bool(workers),
                    "timeout_s": float(timeout_s),
                    "env_delta": env_delta,
                },
                token=auth,
                connect_timeout=5.0,
                read_timeout=max(10.0, timeout_s + 15.0),
            )
            return spec.label, int(resp.get("reaped", 0))
        except Exception as exc:  # noqa: BLE001
            logger.debug("could not reap on remote worker node %s: %s", spec.label, exc)
            return spec.label, 0

    results = await asyncio.gather(*(_one(spec) for spec in remotes))
    return dict(results)


def signal_remote_nodes_sync(nodes: Sequence[WorkerNodeSpec], sig: int, *, token: str | None = None) -> int:
    """Best-effort synchronous ``signal_all`` for emergency shutdown paths (watchdog / second signal)."""

    remotes = [n for n in nodes if not n.is_local]
    if not remotes:
        return 0
    auth = worker_token() if token is None else token
    header: dict[str, Any] = {"op": "signal_all", "sig": int(sig)}
    if auth:
        header["token"] = auth
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    frame = _FRAME_STRUCT.pack(len(header_bytes), 0) + header_bytes
    signalled = 0
    for spec in remotes:
        try:
            with socket.create_connection((spec.host, spec.port), timeout=1.5) as sock:
                sock.settimeout(1.5)
                sock.sendall(frame)
                signalled += 1
        except OSError:
            continue
    return signalled


# --------------------------------------------------------------------------
# Trainer-side pool
# --------------------------------------------------------------------------


@dataclass
class _NodeState:
    spec: WorkerNodeSpec
    index: int
    in_flight: int = 0
    effective_slots: int | None = None
    unhealthy_until: float = 0.0
    consecutive_failures: int = 0
    synced_bindings: dict[str | None, int] = field(default_factory=dict)
    hostname: str = ""

    def __post_init__(self) -> None:
        self.effective_slots = self.spec.slots
        if self.spec.is_local:
            self.hostname = socket.gethostname()


class RemoteWorkerPool:
    """Schedules rollout workers across configured remote daemons (and optionally ``local``)."""

    def __init__(
        self,
        specs: Sequence[WorkerNodeSpec],
        *,
        token: str | None = None,
        connect_timeout_seconds: float = 15.0,
    ) -> None:
        if not specs:
            raise ValueError("RemoteWorkerPool requires at least one WorkerNodeSpec")
        self.specs = list(specs)
        self.token = worker_token() if token is None else token
        self.connect_timeout_seconds = float(connect_timeout_seconds)
        self._nodes = [_NodeState(spec=spec, index=i) for i, spec in enumerate(self.specs)]
        self._rr_cursor = 0
        self._cond_pair: tuple[asyncio.AbstractEventLoop, asyncio.Condition] | None = None
        # policy (None for default) -> (version, raw pickle bytes of sampling_client)
        self._bindings: dict[str | None, tuple[int, bytes]] = {}
        self._pending_tasks: set[asyncio.Task[Any]] = set()

    @property
    def has_local(self) -> bool:
        return any(node.spec.is_local for node in self._nodes)

    @property
    def has_remote(self) -> bool:
        return any(not node.spec.is_local for node in self._nodes)

    @property
    def remote_specs(self) -> list[WorkerNodeSpec]:
        return [node.spec for node in self._nodes if not node.spec.is_local]

    def _cond(self) -> asyncio.Condition:
        loop = asyncio.get_running_loop()
        if self._cond_pair is None or self._cond_pair[0] is not loop:
            self._cond_pair = (loop, asyncio.Condition())
        return self._cond_pair[1]

    def _load_key(self, node: _NodeState) -> tuple[float, int, int]:
        # Prefer nodes with lower relative utilization (in_flight / slots); when slots is unset, normalize by the
        # largest known slot cap (or 64) so capped and uncapped nodes share work smoothly.
        known_caps = [n.effective_slots for n in self._nodes if n.effective_slots is not None]
        denom = float(
            node.effective_slots if node.effective_slots is not None else (max(known_caps) if known_caps else 64)
        )
        tie = (node.index - self._rr_cursor) % len(self._nodes)
        return (node.in_flight / denom, node.in_flight, tie)

    async def _acquire(self, exclude: set[int]) -> _NodeState:
        cond = self._cond()
        async with cond:
            while True:
                now = time.monotonic()
                available: list[_NodeState] = []
                capacity_blocked = False
                for node in self._nodes:
                    if node.index in exclude:
                        continue
                    if node.unhealthy_until > now:
                        continue
                    if node.effective_slots is not None and node.in_flight >= node.effective_slots:
                        capacity_blocked = True
                        continue
                    available.append(node)
                if available:
                    chosen = min(available, key=self._load_key)
                    chosen.in_flight += 1
                    self._rr_cursor = (chosen.index + 1) % len(self._nodes)
                    return chosen
                if capacity_blocked:
                    await cond.wait()
                    continue
                # Every non-excluded node is currently in unhealthy backoff: try the one closest to recovery rather
                # than deadlocking, or raise if every node was already tried on this attempt.
                remaining = [n for n in self._nodes if n.index not in exclude]
                if not remaining:
                    raise RemoteLaunchError("no healthy worker node available")
                chosen = min(remaining, key=lambda n: (n.unhealthy_until, n.in_flight, n.index))
                wait_s = max(0.0, min(chosen.unhealthy_until - now, 2.0))
                if wait_s > 0:
                    with contextlib.suppress(asyncio.TimeoutError):
                        await asyncio.wait_for(cond.wait(), timeout=wait_s)
                    continue
                chosen.in_flight += 1
                self._rr_cursor = (chosen.index + 1) % len(self._nodes)
                return chosen

    async def _release(self, node: _NodeState) -> None:
        cond = self._cond()
        async with cond:
            node.in_flight = max(0, node.in_flight - 1)
            cond.notify_all()

    def _mark_healthy(self, node: _NodeState, *, hostname: str = "", slots: int | None = None) -> None:
        node.consecutive_failures = 0
        node.unhealthy_until = 0.0
        if hostname:
            node.hostname = hostname
        if node.spec.slots is None and slots is not None and slots > 0:
            node.effective_slots = slots

    def _mark_unhealthy(self, node: _NodeState, *, base_backoff: float = 5.0) -> None:
        node.consecutive_failures += 1
        delay = min(30.0, base_backoff * (2 ** min(node.consecutive_failures - 1, 3)))
        node.unhealthy_until = time.monotonic() + delay

    # -- lifecycle & bindings --------------------------------------------

    def record_binding(self, sampling_client: Any, version: int, *, policy: str | None = None) -> None:
        """Record a published sampling client and asynchronously push it to all remote daemons."""

        blob = pickle.dumps(sampling_client, protocol=5)
        self._bindings[policy] = (int(version), blob)
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self._push_binding_all(policy, int(version), blob))
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)

    async def _push_binding_all(self, policy: str | None, version: int, blob: bytes) -> None:
        remotes = [n for n in self._nodes if not n.spec.is_local]
        if not remotes:
            return
        await asyncio.gather(*(self._push_binding_one(node, policy, version, blob) for node in remotes))

    async def _push_binding_one(self, node: _NodeState, policy: str | None, version: int, blob: bytes) -> None:
        try:
            resp, _ = await _rpc_once(
                node.spec,
                {"op": "binding", "policy": policy, "version": version},
                blob,
                token=self.token,
                connect_timeout=self.connect_timeout_seconds,
                read_timeout=15.0,
            )
            if resp.get("ok"):
                node.synced_bindings[policy] = max(node.synced_bindings.get(policy, -1), version)
                self._mark_healthy(node, hostname=str(resp.get("host", "")))
        except Exception as exc:  # noqa: BLE001
            logger.debug("could not push model binding v%s to %s: %s", version, node.spec.label, exc)

    async def warm(
        self,
        request: RolloutWorkerRequest,
        *,
        supervisor_cfg: Mapping[str, Any],
        preload: WorkerPreload,
        env_delta: Mapping[str, str],
        cwd: str,
    ) -> None:
        """Probe remote daemons and ask each to warm its local fork server in parallel."""

        remotes = [n for n in self._nodes if not n.spec.is_local]
        if not remotes:
            return
        payload = pickle.dumps({"request": request, "preload": preload}, protocol=5)

        async def _one(node: _NodeState) -> None:
            try:
                resp, _ = await _rpc_once(
                    node.spec,
                    {
                        "op": "warm",
                        "supervisor_cfg": dict(supervisor_cfg),
                        "env_delta": dict(env_delta),
                        "cwd": cwd,
                    },
                    payload,
                    token=self.token,
                    connect_timeout=self.connect_timeout_seconds,
                    read_timeout=30.0,
                )
                if resp.get("ok"):
                    self._mark_healthy(
                        node,
                        hostname=str(resp.get("host", "")),
                        slots=resp.get("slots"),
                    )
                    logger.info(
                        "remote worker daemon %s (%s, slots=%s) warming fork server",
                        node.spec.label,
                        node.hostname or node.spec.host,
                        node.effective_slots or "unbounded",
                    )
                else:
                    logger.warning("remote worker daemon %s rejected warm: %s", node.spec.label, resp.get("error"))
            except Exception as exc:  # noqa: BLE001
                logger.warning("could not warm remote worker daemon %s: %s", node.spec.label, exc)

        await asyncio.gather(*(_one(node) for node in remotes))

    async def run(
        self,
        request: RolloutWorkerRequest,
        *,
        supervisor_cfg: Mapping[str, Any],
        preload: WorkerPreload,
        env_delta: Mapping[str, str],
        cwd: str,
        log_dir: str | None,
        local_runner: Callable[[], Any],
        on_ready: Callable[[], None] | None = None,
        on_first_call: Callable[[], None] | None = None,
    ) -> WorkerOutcome:
        """Dispatch ``request`` to the least-loaded node; retry pre-launch failures on other nodes."""

        exclude: set[int] = set()
        last_error: Exception | None = None
        while len(exclude) < len(self._nodes):
            node = await self._acquire(exclude)
            try:
                if node.spec.is_local:
                    return await local_runner()
                return await self._run_on_remote(
                    node,
                    request,
                    supervisor_cfg=supervisor_cfg,
                    preload=preload,
                    env_delta=env_delta,
                    cwd=cwd,
                    log_dir=log_dir,
                    on_ready=on_ready,
                    on_first_call=on_first_call,
                )
            except RemoteLaunchError as exc:
                last_error = exc
                exclude.add(node.index)
                self._mark_unhealthy(node, base_backoff=3.0)
                logger.warning(
                    "worker node %s could not launch %s (%s); trying another node",
                    node.spec.label,
                    request.request_id,
                    exc,
                )
            finally:
                await self._release(node)
        raise RemoteLaunchError(str(last_error) if last_error is not None else "all worker nodes failed to launch")

    async def _run_on_remote(
        self,
        node: _NodeState,
        request: RolloutWorkerRequest,
        *,
        supervisor_cfg: Mapping[str, Any],
        preload: WorkerPreload,
        env_delta: Mapping[str, str],
        cwd: str,
        log_dir: str | None,
        on_ready: Callable[[], None] | None,
        on_first_call: Callable[[], None] | None,
    ) -> WorkerOutcome:
        started = time.monotonic()
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(node.spec.host, node.spec.port),
                timeout=self.connect_timeout_seconds,
            )
        except (OSError, asyncio.TimeoutError) as exc:
            raise RemoteLaunchError(f"cannot connect to {node.spec.label}: {exc}") from exc

        launched = False
        remote_pid: int | None = None
        remote_host = node.hostname or node.spec.host
        try:
            enable_tcp_keepalive(writer)

            # Lazily sync any model bindings this daemon hasn't acknowledged yet on the same stream.
            unsynced: dict[str | None, tuple[int, bytes]] = {
                policy: (ver, blob)
                for policy, (ver, blob) in self._bindings.items()
                if ver > node.synced_bindings.get(policy, -1)
            }
            payload = pickle.dumps(
                {"request": request, "preload": preload, "bindings": unsynced},
                protocol=5,
            )
            header: dict[str, Any] = {
                "op": "run",
                "supervisor_cfg": dict(supervisor_cfg),
                "env_delta": dict(env_delta),
                "cwd": cwd,
                "log_dir": log_dir,
            }
            if self.token:
                header["token"] = self.token
            await asyncio.wait_for(
                write_frame(writer, header, payload), timeout=max(30.0, self.connect_timeout_seconds)
            )
            for policy, (ver, _) in unsynced.items():
                node.synced_bindings[policy] = max(node.synced_bindings.get(policy, -1), ver)

            while True:
                msg, body = await read_frame(reader)
                event = msg.get("event")
                if event == "launch":
                    launched = True
                    remote_pid = msg.get("pid")
                    remote_host = str(msg.get("host") or remote_host)
                    self._mark_healthy(node, hostname=remote_host, slots=msg.get("slots"))
                elif event == "ready":
                    if on_ready is not None:
                        with contextlib.suppress(Exception):
                            on_ready()
                elif event == "first_call":
                    if on_first_call is not None:
                        with contextlib.suppress(Exception):
                            on_first_call()
                elif event == "outcome":
                    self._mark_healthy(node, hostname=str(msg.get("host") or remote_host), slots=msg.get("slots"))
                    outcome = pickle.loads(body)
                    if not isinstance(outcome, WorkerOutcome):
                        raise ConnectionError(f"unexpected outcome type {type(outcome).__name__}")
                    return outcome
                elif event == "launch_failed":
                    raise RemoteLaunchError(str(msg.get("error", "remote launch failed")))
                elif event == "error":
                    err = str(msg.get("error", "remote worker error"))
                    if not launched:
                        raise RemoteLaunchError(err)
                    raise ConnectionError(err)
                else:
                    logger.debug("ignoring unknown event %r from %s", event, node.spec.label)
        except asyncio.CancelledError:
            with contextlib.suppress(Exception):
                cancel_hdr: dict[str, Any] = {"op": "cancel"}
                if self.token:
                    cancel_hdr["token"] = self.token
                await asyncio.wait_for(write_frame(writer, cancel_hdr), timeout=2.0)
            raise
        except RemoteLaunchError:
            raise
        except (EOFError, ConnectionError, OSError) as exc:
            self._mark_unhealthy(node, base_backoff=5.0)
            if not launched:
                raise RemoteLaunchError(f"lost connection to {node.spec.label} before launch: {exc}") from exc
            logger.warning(
                "lost connection to worker node %s while running %s (pid=%s): %s",
                node.spec.label,
                request.request_id,
                remote_pid,
                exc,
            )
            return WorkerOutcome(
                response=None,
                returncode=None,
                disposition="worker_crashed",
                killed_by_parent=False,
                diag={"remote_disconnect": str(exc)},
                launch_seconds=0.0,
                wall_seconds=time.monotonic() - started,
                retried=False,
                worker_pid=remote_pid,
                log_path=os.path.join(log_dir, f"{request.request_id}.log") if log_dir else None,
                request_id=request.request_id,
                worker_host=remote_host,
            )
        finally:
            _close_writer_quietly(writer)
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)

    def close(self) -> None:
        """Cancel pending background binding pushes and notify remote daemons to close idle fork servers."""

        for task in list(self._pending_tasks):
            task.cancel()
        self._pending_tasks.clear()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        for node in self._nodes:
            if not node.spec.is_local:
                loop.create_task(self._close_one(node))

    async def _close_one(self, node: _NodeState) -> None:
        with contextlib.suppress(Exception):
            await _rpc_once(
                node.spec,
                {"op": "close"},
                token=self.token,
                connect_timeout=2.0,
                read_timeout=2.0,
            )
