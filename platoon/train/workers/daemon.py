"""Per-node rollout worker daemon (``python -m platoon.train.workers.daemon`` / ``platoon worker-daemon``).

Runs on each worker host in a multi-node training job and wraps a local
:class:`~platoon.train.workers.supervisor.RolloutWorkerSupervisor` so every worker host gets:

* its own fork server (:mod:`platoon.train.workers.fork_servers`),
* its own node-local scratch/IPC directory (:func:`~platoon.train.workers.protocol.ipc_dir`),
* local ``pidfd``-based process-group reaping and sandbox cleanup,
* parallel toolchain staging into node-local scratch, and
* automatic cancellation and reaping of in-flight workers when the trainer cancels or disconnects.

Start on a worker node::

    platoon worker-daemon --host 0.0.0.0 --port 19100 --slots 256

Then point ``platoon train`` at all worker endpoints via ``PLATOON_WORKER_NODES`` (or
``train.workflow_config.worker_nodes``)::

    PLATOON_WORKER_NODES="10.0.0.2:19100?slots=256,10.0.0.3:19100?slots=256" platoon train ...
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import os
import pickle
import signal
import socket
import threading
from collections.abc import Mapping
from dataclasses import replace
from typing import Any

from platoon.train.reaping import RunReaper
from platoon.train.startup import WorkerPreload
from platoon.train.workers.outcomes import WorkerOutcome
from platoon.train.workers.protocol import (
    PolicyRolloutWorkerRequest,
    RolloutWorkerRequest,
    binding_path,
    ipc_dir,
)
from platoon.train.workers.remote import (
    DEFAULT_DAEMON_PORT,
    enable_tcp_keepalive,
    merge_daemon_env,
    read_frame,
    verify_token,
    worker_token,
    write_frame,
)
from platoon.train.workers.supervisor import (
    WORKER_ENV_OVERRIDES,
    WORKER_ENV_REMOVED,
    WORKER_MODULE,
    RolloutWorkerSupervisor,
    signal_live_workers,
)

logger = logging.getLogger(__name__)

__all__ = ["WorkerDaemon", "serve_worker_daemon"]

_DAEMON_ENV_APPLY_KEYS = (
    "PLATOON_SITE",
    "HF_HOME",
    "HF_HUB_OFFLINE",
    "APPTAINER_CACHEDIR",
    "SINGULARITY_CACHEDIR",
    "HPC_SANDBOX_IMAGE_CACHE",
    "http_proxy",
    "https_proxy",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "no_proxy",
    "NO_PROXY",
)


def _mem_available_bytes() -> int:
    try:
        with open("/proc/meminfo", "rb") as handle:
            for line in handle:
                if line.startswith(b"MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except Exception:
        pass
    return 0


def _daemon_env_overrides(daemon_base: Mapping[str, str], trainer_env: Mapping[str, str] | None) -> dict[str, str]:
    """Compute ``supervisor.env_overrides`` without clobbering ``WORKER_ENV_OVERRIDES``."""

    merged = merge_daemon_env(daemon_base, trainer_env)
    for key in WORKER_ENV_OVERRIDES:
        merged.pop(key, None)
    for key in WORKER_ENV_REMOVED:
        merged.pop(key, None)
    return merged


def _localize_request(request: RolloutWorkerRequest, scratch_dir: str) -> RolloutWorkerRequest:
    """Rewrite node-local IPC & binding paths on ``request`` to this daemon's local ``scratch_dir``."""

    model = request.model
    if model.binding_path:
        model = replace(model, binding_path=binding_path(scratch_dir))
    updates: dict[str, Any] = {
        "response_path": os.path.join(scratch_dir, f"{request.request_id}.res"),
        "ready_path": os.path.join(scratch_dir, f"{request.request_id}.ready"),
        "model": model,
    }
    if isinstance(request, PolicyRolloutWorkerRequest) and request.policies:
        updates["policies"] = {
            pid: (replace(b, binding_path=binding_path(scratch_dir, pid)) if b.binding_path else b)
            for pid, b in request.policies.items()
        }
    return replace(request, **updates)


class WorkerDaemon:
    """Async TCP server wrapping a local :class:`RolloutWorkerSupervisor` on one worker host."""

    def __init__(
        self,
        *,
        host: str = "0.0.0.0",
        port: int = DEFAULT_DAEMON_PORT,
        slots: int | None = None,
        token: str | None = None,
        scratch_dir: str | None = None,
    ) -> None:
        self.host = host
        self.port = int(port)
        self.slots = int(slots) if slots is not None else None
        self.token = worker_token() if token is None else token
        self.scratch_dir = scratch_dir or ipc_dir()
        self.hostname = socket.gethostname()
        self._base_env = dict(os.environ)
        self._server: asyncio.AbstractServer | None = None
        self._supervisor: RolloutWorkerSupervisor | None = None
        self._supervisor_key: tuple[Any, ...] | None = None
        self._supervisor_lock = asyncio.Lock()
        self._active_runs: set[asyncio.Task[Any]] = set()
        self._in_flight = 0
        self._published_versions: dict[str | None, int] = {}
        self._binding_lock = threading.Lock()

    @property
    def bound_port(self) -> int:
        if self._server is not None and self._server.sockets:
            return int(self._server.sockets[0].getsockname()[1])
        return self.port

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._handle_client, self.host, self.port, backlog=1024)
        logger.info(
            "platoon worker daemon listening on %s:%d (host=%s, slots=%s, scratch=%s)",
            self.host,
            self.bound_port,
            self.hostname,
            self.slots if self.slots is not None else "unbounded",
            self.scratch_dir,
        )

    async def stop(self) -> None:
        """Stop accepting connections, cancel & reap active rollouts, and close the local fork server."""

        if self._server is not None:
            self._server.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self._server.wait_closed(), timeout=2.0)
            self._server = None
        if self._active_runs:
            logger.info(
                "cancelling %d active rollout(s) on %s for daemon shutdown", len(self._active_runs), self.hostname
            )
            tasks = list(self._active_runs)
            for task in tasks:
                task.cancel()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), timeout=30.0)
        if self._supervisor is not None:
            self._supervisor.close()
            self._supervisor = None
            self._supervisor_key = None

    def _apply_daemon_env_defaults(self, env_delta: Mapping[str, str] | None) -> None:
        if not env_delta:
            return
        for key in _DAEMON_ENV_APPLY_KEYS:
            if key in env_delta and key not in os.environ:
                os.environ[key] = env_delta[key]

    def _apply_cwd(self, cwd: str | None) -> None:
        if cwd and os.path.isdir(cwd):
            with contextlib.suppress(OSError):
                if os.getcwd() != os.path.realpath(cwd):
                    os.chdir(cwd)

    async def _get_supervisor(
        self,
        supervisor_cfg: Mapping[str, Any],
        preload: WorkerPreload | None,
        env_delta: Mapping[str, str] | None,
        cwd: str | None,
    ) -> RolloutWorkerSupervisor:
        self._apply_daemon_env_defaults(env_delta)
        self._apply_cwd(cwd)
        env_overrides = _daemon_env_overrides(self._base_env, env_delta)
        cfg_key = (
            str(supervisor_cfg.get("module", WORKER_MODULE)),
            str(supervisor_cfg.get("start_method", "exec")),
            float(supervisor_cfg.get("termination_grace_seconds", 10.0)),
            float(supervisor_cfg.get("parent_grace_seconds", 60.0)),
            int(supervisor_cfg.get("mem_available_floor_bytes", 0)),
            float(supervisor_cfg.get("ready_poll_seconds", 0.2)),
            float(supervisor_cfg.get("orphaned_session_timeout_seconds", 10.0)),
            float(supervisor_cfg.get("orphaned_sandbox_timeout_seconds", 120.0)),
            tuple(sorted(env_overrides.items())),
            preload.modules if preload is not None else (),
            repr(preload.prepare) if preload is not None else "",
        )
        async with self._supervisor_lock:
            if self._supervisor is not None and self._supervisor_key == cfg_key:
                return self._supervisor
            if self._supervisor is not None:
                self._supervisor.close()
            self._supervisor = RolloutWorkerSupervisor(
                module=str(supervisor_cfg.get("module", WORKER_MODULE)),
                scratch_dir=self.scratch_dir,
                termination_grace_seconds=float(supervisor_cfg.get("termination_grace_seconds", 10.0)),
                parent_grace_seconds=float(supervisor_cfg.get("parent_grace_seconds", 60.0)),
                mem_available_floor_bytes=int(supervisor_cfg.get("mem_available_floor_bytes", 0)),
                env_overrides=env_overrides,
                launch_retries=0,  # retries & node failover are owned by the trainer pool
                ready_poll_seconds=float(supervisor_cfg.get("ready_poll_seconds", 0.2)),
                orphaned_session_timeout_seconds=float(supervisor_cfg.get("orphaned_session_timeout_seconds", 10.0)),
                orphaned_sandbox_timeout_seconds=float(supervisor_cfg.get("orphaned_sandbox_timeout_seconds", 120.0)),
                start_method=str(supervisor_cfg.get("start_method", "exec")),
                preload=preload,
                worker_nodes=(),  # daemon always executes locally on this node
            )
            self._supervisor_key = cfg_key
            return self._supervisor

    def _publish_binding_local(self, policy: str | None, version: int, blob: bytes) -> None:
        with self._binding_lock:
            if version <= self._published_versions.get(policy, -1):
                return
            from platoon.train.workers.binding import publish_binding

            client = pickle.loads(blob)
            path = binding_path(self.scratch_dir, policy)
            publish_binding(client, version, path)
            self._published_versions[policy] = version

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        enable_tcp_keepalive(writer)
        try:
            header, payload = await read_frame(reader)
            if not verify_token(header.get("token"), self.token):
                await write_frame(writer, {"ok": False, "error": "unauthorized"})
                return
            op = header.get("op")
            if op == "health":
                await write_frame(
                    writer,
                    {
                        "ok": True,
                        "host": self.hostname,
                        "slots": self.slots,
                        "in_flight": self._in_flight,
                        "mem_available_bytes": _mem_available_bytes(),
                        "cpu_count": os.cpu_count() or 1,
                    },
                )
            elif op == "binding":
                policy = header.get("policy")
                version = int(header.get("version", 0))
                await asyncio.to_thread(self._publish_binding_local, policy, version, payload)
                await write_frame(writer, {"ok": True, "host": self.hostname})
            elif op == "warm":
                data = pickle.loads(payload)
                supervisor = await self._get_supervisor(
                    header.get("supervisor_cfg") or {},
                    data.get("preload"),
                    header.get("env_delta"),
                    header.get("cwd"),
                )
                req = _localize_request(data["request"], supervisor.scratch_dir)
                await supervisor.warm(req)
                await write_frame(writer, {"ok": True, "host": self.hostname, "slots": self.slots})
            elif op == "stage_toolchains":
                self._apply_daemon_env_defaults(header.get("env_delta"))
                toolchains = list(header.get("toolchains") or ())
                if toolchains:
                    from platoon.harness.toolchains import prestage

                    await asyncio.to_thread(prestage, toolchains, log=logger.info)
                await write_frame(writer, {"ok": True, "host": self.hostname})
            elif op == "reap":
                self._apply_daemon_env_defaults(header.get("env_delta"))
                reaper = RunReaper(
                    header["run_dir"],
                    [(p, opts) for p, opts in (header.get("providers") or ())],
                    label=header.get("label") or None,
                    timeout_s=float(header.get("timeout_s", 120.0)),
                    worker_nodes=(),  # reap locally on this node only
                )
                count = await reaper.areap(
                    f"on worker host {self.hostname}",
                    workers=bool(header.get("workers", False)),
                    own=False,
                )
                await write_frame(writer, {"ok": True, "host": self.hostname, "reaped": count})
            elif op == "signal_all":
                sig = int(header.get("sig", int(signal.SIGTERM)))
                count = signal_live_workers(sig)
                await write_frame(writer, {"ok": True, "host": self.hostname, "signalled": count})
            elif op == "close":
                async with self._supervisor_lock:
                    if self._supervisor is not None:
                        self._supervisor.close()
                await write_frame(writer, {"ok": True, "host": self.hostname})
            elif op == "run":
                await self._handle_run(header, payload, reader, writer)
            else:
                await write_frame(writer, {"ok": False, "error": f"unknown op {op!r}"})
        except (EOFError, ConnectionResetError, BrokenPipeError):
            pass
        except Exception as exc:  # noqa: BLE001
            logger.exception("worker daemon error handling client")
            with contextlib.suppress(Exception):
                await write_frame(writer, {"ok": False, "event": "error", "error": str(exc)})
        finally:
            with contextlib.suppress(Exception):
                writer.close()
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)

    async def _handle_run(
        self,
        header: Mapping[str, Any],
        payload: bytes,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
    ) -> None:
        data = pickle.loads(payload)
        bindings: Mapping[str | None, tuple[int, bytes]] = data.get("bindings") or {}
        for policy, (ver, blob) in bindings.items():
            await asyncio.to_thread(self._publish_binding_local, policy, int(ver), blob)

        supervisor = await self._get_supervisor(
            header.get("supervisor_cfg") or {},
            data.get("preload"),
            header.get("env_delta"),
            header.get("cwd"),
        )
        local_request = _localize_request(data["request"], supervisor.scratch_dir)
        log_dir = header.get("log_dir")

        write_lock = asyncio.Lock()
        send_tasks: set[asyncio.Task[Any]] = set()

        def _enqueue_event(ev: dict[str, Any]) -> None:
            async def _send() -> None:
                async with write_lock:
                    with contextlib.suppress(Exception):
                        await write_frame(writer, ev)

            task = asyncio.create_task(_send())
            send_tasks.add(task)
            task.add_done_callback(send_tasks.discard)

        def _on_launch(pid: int) -> None:
            _enqueue_event({"event": "launch", "pid": pid, "host": self.hostname, "slots": self.slots})

        def _on_ready() -> None:
            _enqueue_event({"event": "ready"})

        def _on_first_call() -> None:
            _enqueue_event({"event": "first_call"})

        async def _watch_cancel() -> str:
            while True:
                try:
                    ctrl, _ = await read_frame(reader)
                except (EOFError, ConnectionError, OSError):
                    return "disconnect"
                if ctrl.get("op") == "cancel":
                    return "cancel"

        self._in_flight += 1
        run_task = asyncio.create_task(
            supervisor.run(
                local_request,
                log_dir=log_dir,
                on_launch=_on_launch,
                on_ready=_on_ready,
                on_first_call=_on_first_call,
            )
        )
        self._active_runs.add(run_task)
        cancel_task = asyncio.create_task(_watch_cancel())
        try:
            done, _ = await asyncio.wait({run_task, cancel_task}, return_when=asyncio.FIRST_COMPLETED)
            if cancel_task in done and not run_task.done():
                reason = cancel_task.result()
                logger.debug(
                    "cancelling rollout worker %s on %s due to client %s",
                    local_request.request_id,
                    self.hostname,
                    reason,
                )
                run_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await run_task
                return
            cancel_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await cancel_task
            outcome: WorkerOutcome = run_task.result()
            outcome = replace(outcome, worker_host=self.hostname)
            if send_tasks:
                await asyncio.gather(*list(send_tasks), return_exceptions=True)
            async with write_lock:
                if outcome.disposition == "worker_launch_failed" and outcome.worker_pid is None:
                    await write_frame(
                        writer,
                        {
                            "event": "launch_failed",
                            "error": f"worker launch failed on {self.hostname}",
                            "host": self.hostname,
                        },
                    )
                else:
                    await write_frame(
                        writer,
                        {"event": "outcome", "host": self.hostname, "slots": self.slots},
                        pickle.dumps(outcome, protocol=5),
                    )
        except asyncio.CancelledError:
            cancel_task.cancel()
            if not run_task.done():
                run_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await run_task
            raise
        finally:
            self._active_runs.discard(run_task)
            self._in_flight = max(0, self._in_flight - 1)


async def serve_worker_daemon(
    *,
    host: str = "0.0.0.0",
    port: int = DEFAULT_DAEMON_PORT,
    slots: int | None = None,
    token: str | None = None,
) -> None:
    """Run :class:`WorkerDaemon` until SIGTERM or SIGINT, then cleanly reap and exit."""

    daemon = WorkerDaemon(host=host, port=port, slots=slots, token=token)
    await daemon.start()
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, stop_event.set)
    try:
        await stop_event.wait()
    finally:
        await daemon.stop()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run a Platoon multi-node rollout worker daemon.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument(
        "--port", type=int, default=DEFAULT_DAEMON_PORT, help=f"TCP port (default: {DEFAULT_DAEMON_PORT})"
    )
    parser.add_argument("--slots", type=int, default=None, help="Optional max concurrent rollout workers on this node")
    parser.add_argument("--token", default=None, help="Shared secret token (default: PLATOON_WORKER_TOKEN env var)")
    parser.add_argument("--log-level", default="INFO", help="Logging level (default: INFO)")
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, str(args.log_level).upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    try:
        asyncio.run(serve_worker_daemon(host=args.host, port=args.port, slots=args.slots, token=args.token))
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
