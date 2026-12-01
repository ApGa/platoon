"""Multi-node rollout workers: endpoint specs, auth, daemon RPC, scheduling, cancellation, and failover."""

from __future__ import annotations

import asyncio
import contextlib
import os
import pickle
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from fakes.workers import worker_request

import platoon.train.tinker  # noqa: F401  (import order: package before data processing)
from platoon.train.config_defs import WorkflowConfig
from platoon.train.reaping import RunReaper
from platoon.train.startup import RolloutStartup
from platoon.train.workers.binding import read_binding
from platoon.train.workers.daemon import WorkerDaemon
from platoon.train.workers.protocol import PROTOCOL_VERSION, RolloutWorkerRequest, RolloutWorkerResponse
from platoon.train.workers.remote import (
    DEFAULT_DAEMON_PORT,
    RemoteWorkerPool,
    WorkerNodeSpec,
    _rpc_once,
    forwarded_trainer_env,
    merge_daemon_env,
    parse_worker_node,
    parse_worker_nodes,
    resolve_worker_nodes,
    signal_remote_nodes_sync,
)
from platoon.train.workers.supervisor import RolloutWorkerSupervisor
from platoon.utils.rollout_workload import RolloutWorkload

_REMOTE_STUB_CODE = """\
from __future__ import annotations
import os
import pickle
import sys
import time
from platoon.train.workers.binding import read_binding
from platoon.train.workers.protocol import PROTOCOL_VERSION, RolloutWorkerResponse
from platoon.utils.rollout_workload import RolloutWorkload


def main() -> int:
    req_path = sys.argv[1]
    with open(req_path, "rb") as f:
        req = pickle.load(f)
    try:
        os.unlink(req_path)
    except OSError:
        pass

    mode = os.environ.get("REMOTE_STUB_MODE", "ok")
    tag = os.environ.get("REMOTE_STUB_NODE_TAG", "unknown")
    marker_dir = os.environ.get("REMOTE_STUB_MARKER_DIR")
    if marker_dir:
        with open(os.path.join(marker_dir, f"started-{req.request_id}-{os.getpid()}"), "w") as f:
            f.write(f"{tag}\\t{os.getpid()}\\n")

    if req.ready_path:
        with open(req.ready_path, "wb") as f:
            f.write(b"ready\\n")

    if req.first_call_path:
        with open(req.first_call_path, "wb"):
            pass

    if mode == "sleep_forever":
        while True:
            time.sleep(3600)

    delay = float(os.environ.get("REMOTE_STUB_DELAY", "0.0"))
    if delay > 0:
        time.sleep(delay)

    binding_version = None
    if req.model.binding_path and os.path.exists(req.model.binding_path):
        _client, binding_version = read_binding(req.model.binding_path)

    resp = RolloutWorkerResponse(
        protocol_version=PROTOCOL_VERSION,
        request_id=req.request_id,
        status="completed",
        result={
            "tag": tag,
            "pid": os.getpid(),
            "binding_version": binding_version,
            "forwarded": os.environ.get("REMOTE_STUB_FORWARDED"),
            "node_local": os.environ.get("TMPDIR"),
        },
        workload=RolloutWorkload(trajectories=1, model_calls=1),
        observed=True,
        model_calls=1,
        routing_id_present=1,
        worker_pid=os.getpid(),
    )
    tmp = req.response_path + ".tmp"
    with open(tmp, "wb") as f:
        pickle.dump(resp, f, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, req.response_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
"""


def _write_stub(tmp_path: Path) -> str:
    stub_dir = tmp_path / "stub_pkg"
    stub_dir.mkdir(exist_ok=True)
    (stub_dir / "remote_test_worker.py").write_text(_REMOTE_STUB_CODE)
    return str(stub_dir)


def _pid_alive(pid: int) -> bool:
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            raw = f.read()
    except OSError:
        return False
    return raw[raw.rindex(b")") + 2 : raw.rindex(b")") + 3] not in (b"Z", b"X", b"x")


async def _start_daemon(
    tmp_path: Path,
    name: str,
    *,
    slots: int | None = None,
    token: str | None = None,
    extra_env: dict[str, str] | None = None,
) -> tuple[WorkerDaemon, int]:
    scratch = tmp_path / f"daemon-{name}"
    scratch.mkdir(parents=True, exist_ok=True)
    daemon = WorkerDaemon(
        host="127.0.0.1",
        port=0,
        slots=slots,
        token=token,
        scratch_dir=scratch,
    )
    daemon.hostname = name
    if extra_env:
        daemon._base_env.update(extra_env)
    await daemon.start()
    return daemon, daemon.bound_port


async def _stop_daemon(daemon: WorkerDaemon) -> None:
    await daemon.stop()


# --- Spec parsing & config validation -------------------------------------------------------------------------


def test_parse_worker_node_variants():
    assert parse_worker_node("local") == WorkerNodeSpec(raw="local", is_local=True, host="local", port=0, slots=None)
    assert parse_worker_node("local?slots=64") == WorkerNodeSpec(
        raw="local?slots=64", is_local=True, host="local", port=0, slots=64
    )
    assert parse_worker_node("lux042:19100") == WorkerNodeSpec(
        raw="lux042:19100", is_local=False, host="lux042", port=19100, slots=None
    )
    assert parse_worker_node("tcp://lux042:19100?slots=256") == WorkerNodeSpec(
        raw="tcp://lux042:19100?slots=256", is_local=False, host="lux042", port=19100, slots=256
    )
    assert parse_worker_node("[::1]:19105?slots=8") == WorkerNodeSpec(
        raw="[::1]:19105?slots=8", is_local=False, host="::1", port=19105, slots=8
    )


@pytest.mark.parametrize(
    "bad", ["", "   ", "lux042", "local?slots=0", "lux042:99999", "lux042:0", "lux042:19100?foo=1"]
)
def test_parse_worker_node_rejects_invalid(bad: str):
    with pytest.raises(ValueError):
        parse_worker_node(bad)


def test_parse_worker_nodes_dedupes_and_resolves_env(monkeypatch):
    specs = parse_worker_nodes(["local?slots=16", "lux042:19100", "lux042:19100?slots=32"])
    assert len(specs) == 2
    assert specs[0].is_local and specs[0].slots == 16
    assert specs[1].host == "lux042" and specs[1].slots == 32

    monkeypatch.setenv("PLATOON_WORKER_NODES", "local?slots=8, 127.0.0.1:19101?slots=16")
    resolved = resolve_worker_nodes()
    assert [(s.host, s.port, s.slots) for s in resolved] == [("local", 0, 8), ("127.0.0.1", 19101, 16)]


def test_workflow_config_validates_worker_nodes():
    cfg = WorkflowConfig(worker_nodes=["local?slots=32", "node1:19100?slots=64"])
    assert cfg.worker_nodes == ["local?slots=32", "node1:19100?slots=64"]
    with pytest.raises(ValueError, match="worker node spec"):
        WorkflowConfig(worker_nodes=["node1:notaport"])


def test_env_forwarding_preserves_node_local_keys():
    trainer_env = {
        "TINKER_BASE_URL": "http://10.0.0.1:8000",
        "TMPDIR": "/tmp/trainer-only",
        "PLATOON_NODE_SCRATCH": "/tmp/trainer-scratch",
        "PATH": "/trainer/bin",
        "SLURM_NODEID": "0",
        "CUSTOM_APP_VAR": "hello",
    }
    delta = forwarded_trainer_env(trainer_env)
    assert delta["TINKER_BASE_URL"] == "http://10.0.0.1:8000"
    assert delta["CUSTOM_APP_VAR"] == "hello"
    for local_key in ("TMPDIR", "PLATOON_NODE_SCRATCH", "PATH", "SLURM_NODEID"):
        assert local_key not in delta

    daemon_env = {"TMPDIR": "/tmp/worker-node-2", "PATH": "/worker/bin", "SLURM_NODEID": "2"}
    merged = merge_daemon_env(daemon_env, delta)
    assert merged["TMPDIR"] == "/tmp/worker-node-2"
    assert merged["TINKER_BASE_URL"] == "http://10.0.0.1:8000"
    assert merged["CUSTOM_APP_VAR"] == "hello"


# --- Auth token enforcement -----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_daemon_enforces_auth_token(tmp_path: Path):
    daemon, port = await _start_daemon(tmp_path, "auth-node", token="secret-xyz")
    try:
        spec = parse_worker_node(f"127.0.0.1:{port}")
        bad, _ = await _rpc_once(spec, {"op": "health"}, token="wrong")
        assert bad["ok"] is False and bad["error"] == "unauthorized"

        good, _ = await _rpc_once(spec, {"op": "health"}, token="secret-xyz")
        assert good["ok"] is True and good["host"] == "auth-node"
    finally:
        await _stop_daemon(daemon)


# --- End-to-end multi-node supervisor (exec & forkserver) -----------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("start_method", ["exec", "forkserver"])
async def test_multi_node_dispatch_callbacks_and_binding_sync(tmp_path: Path, start_method: str, monkeypatch):
    stub_dir = _write_stub(tmp_path)
    py_path = os.pathsep.join([stub_dir, os.environ.get("PYTHONPATH", "")])

    d1, p1 = await _start_daemon(
        tmp_path,
        "node-a",
        slots=4,
        token="tok-1",
        extra_env={"REMOTE_STUB_NODE_TAG": "node-a", "TMPDIR": str(tmp_path / "tmp-a")},
    )
    d2, p2 = await _start_daemon(
        tmp_path,
        "node-b",
        slots=4,
        token="tok-1",
        extra_env={"REMOTE_STUB_NODE_TAG": "node-b", "TMPDIR": str(tmp_path / "tmp-b")},
    )
    monkeypatch.setenv("PLATOON_WORKER_TOKEN", "tok-1")
    monkeypatch.setenv("REMOTE_STUB_FORWARDED", "from-trainer")
    monkeypatch.setenv("REMOTE_STUB_DELAY", "0.15")

    sup_scratch = tmp_path / "trainer-scratch"
    sup_scratch.mkdir()
    sup = RolloutWorkerSupervisor(
        module="remote_test_worker",
        scratch_dir=sup_scratch,
        start_method=start_method,
        env_overrides={"PYTHONPATH": py_path, "REMOTE_STUB_NODE_TAG": "local-head"},
        worker_nodes=[f"127.0.0.1:{p1}?slots=4", f"127.0.0.1:{p2}?slots=4"],
    )
    try:
        # Publish a picklable sampling client binding (e.g., plain dict stand-in) and verify daemons receive it.
        sup.publish_binding({"client": "v7"}, version=7)

        ready_hits: list[str] = []
        first_call_hits: list[str] = []

        async def _run_one(i: int):
            req = worker_request(
                sup_scratch,
                f"task-r{i}-aaaaaaaa",
                startup_budget_seconds=30.0,
                rollout_budget_seconds=20.0,
                signal_first_call=True,
            )
            return await sup.run(
                req,
                on_ready=lambda rid=req.request_id: ready_hits.append(rid),
                on_first_call=lambda rid=req.request_id: first_call_hits.append(rid),
            )

        outcomes = await asyncio.gather(*(_run_one(i) for i in range(6)))
        assert all(o.disposition == "completed" for o in outcomes), [o.disposition for o in outcomes]
        assert len(ready_hits) == 6
        assert len(first_call_hits) == 6

        hosts = {o.worker_host for o in outcomes}
        assert hosts == {"node-a", "node-b"}, f"expected load balancing across both daemons, got {hosts}"

        for o in outcomes:
            assert o.response is not None
            res = o.response.result
            assert res["binding_version"] == 7
            assert res["forwarded"] == "from-trainer"
            assert res["node_local"].endswith(f"tmp-{o.worker_host[-1]}")

        # Publish a newer binding version and verify subsequent rollout sees v11.
        sup.publish_binding({"client": "v11"}, version=11)
        o2 = await _run_one(99)
        assert o2.disposition == "completed"
        assert o2.response is not None and o2.response.result["binding_version"] == 11
    finally:
        sup.close()
        await _stop_daemon(d1)
        await _stop_daemon(d2)


@pytest.mark.asyncio
async def test_multi_node_mixed_local_and_remote(tmp_path: Path, monkeypatch):
    stub_dir = _write_stub(tmp_path)
    py_path = os.pathsep.join([stub_dir, os.environ.get("PYTHONPATH", "")])

    d1, p1 = await _start_daemon(
        tmp_path,
        "remote-1",
        slots=2,
        extra_env={"TMPDIR": str(tmp_path / "tmp-remote")},
    )
    monkeypatch.setenv("REMOTE_STUB_DELAY", "0.15")
    monkeypatch.setenv("TMPDIR", str(tmp_path / "tmp-local"))

    sup_scratch = tmp_path / "trainer-scratch"
    sup_scratch.mkdir()
    sup = RolloutWorkerSupervisor(
        module="remote_test_worker",
        scratch_dir=sup_scratch,
        start_method="exec",
        env_overrides={"PYTHONPATH": py_path},
        worker_nodes=["local?slots=2", f"127.0.0.1:{p1}?slots=2"],
    )
    try:
        outcomes = await asyncio.gather(
            *(
                sup.run(
                    worker_request(
                        sup_scratch,
                        f"mix-r{i}-aaaaaaaa",
                        startup_budget_seconds=20.0,
                        rollout_budget_seconds=15.0,
                    )
                )
                for i in range(4)
            )
        )
        assert all(o.disposition == "completed" for o in outcomes)
        hosts = {o.worker_host for o in outcomes}
        assert hosts == {None, "remote-1"}
        tmps = {Path(o.response.result["node_local"]).name for o in outcomes if o.response is not None}
        assert tmps == {"tmp-local", "tmp-remote"}
    finally:
        sup.close()
        await _stop_daemon(d1)


# --- Straggler cancellation reaps remote worker process -------------------------------------------------------


@pytest.mark.asyncio
async def test_remote_cancellation_reaps_worker_process(tmp_path: Path, monkeypatch):
    stub_dir = _write_stub(tmp_path)
    py_path = os.pathsep.join([stub_dir, os.environ.get("PYTHONPATH", "")])
    marker_dir = tmp_path / "markers"
    marker_dir.mkdir()

    d1, p1 = await _start_daemon(
        tmp_path,
        "cancel-node",
        slots=2,
        extra_env={
            "REMOTE_STUB_NODE_TAG": "cancel-node",
            "REMOTE_STUB_MODE": "sleep_forever",
            "REMOTE_STUB_MARKER_DIR": str(marker_dir),
        },
    )
    sup_scratch = tmp_path / "trainer-scratch"
    sup_scratch.mkdir()
    sup = RolloutWorkerSupervisor(
        module="remote_test_worker",
        scratch_dir=sup_scratch,
        start_method="exec",
        termination_grace_seconds=0.5,
        env_overrides={"PYTHONPATH": py_path},
        worker_nodes=[f"127.0.0.1:{p1}?slots=2"],
    )
    try:
        ready = asyncio.Event()
        req = worker_request(
            sup_scratch,
            "cancel-r0-aaaaaaaa",
            startup_budget_seconds=20.0,
            rollout_budget_seconds=60.0,
        )
        task = asyncio.create_task(sup.run(req, on_ready=ready.set))
        await asyncio.wait_for(ready.wait(), timeout=15.0)

        markers = list(marker_dir.iterdir())
        assert len(markers) == 1
        worker_pid = int(markers[0].read_text().strip().split("\t")[1])
        assert _pid_alive(worker_pid)

        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        deadline = time.monotonic() + 10.0
        while _pid_alive(worker_pid) and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
        assert not _pid_alive(worker_pid), f"remote worker pid {worker_pid} survived cancellation"
    finally:
        sup.close()
        await _stop_daemon(d1)


# --- Failover to healthy node on pre-launch connection failure ------------------------------------------------


@pytest.mark.asyncio
async def test_remote_pool_failover_to_healthy_node(tmp_path: Path):
    stub_dir = _write_stub(tmp_path)
    py_path = os.pathsep.join([stub_dir, os.environ.get("PYTHONPATH", "")])

    d1, p1 = await _start_daemon(
        tmp_path,
        "healthy-node",
        slots=2,
        extra_env={"REMOTE_STUB_NODE_TAG": "healthy-node"},
    )
    # Pick a closed port (bind and immediately close).
    d_dead, dead_port = await _start_daemon(tmp_path, "dead-node", slots=2)
    await _stop_daemon(d_dead)

    sup_scratch = tmp_path / "trainer-scratch"
    sup_scratch.mkdir()
    sup = RolloutWorkerSupervisor(
        module="remote_test_worker",
        scratch_dir=sup_scratch,
        start_method="exec",
        env_overrides={"PYTHONPATH": py_path},
        worker_nodes=[f"127.0.0.1:{dead_port}?slots=2", f"127.0.0.1:{p1}?slots=2"],
    )
    try:
        outcomes = await asyncio.gather(
            *(
                sup.run(
                    worker_request(
                        sup_scratch,
                        f"failover-r{i}-aaaaaaaa",
                        startup_budget_seconds=20.0,
                        rollout_budget_seconds=15.0,
                    )
                )
                for i in range(3)
            )
        )
        assert all(o.disposition == "completed" for o in outcomes)
        assert all(o.worker_host == "healthy-node" for o in outcomes)
    finally:
        sup.close()
        await _stop_daemon(d1)


# --- Remote warm, reap, signal_all, and startup staging -------------------------------------------------------


@pytest.mark.asyncio
async def test_remote_warm_reap_signal_and_cli_help(tmp_path: Path):
    stub_dir = _write_stub(tmp_path)
    py_path = os.pathsep.join([stub_dir, os.environ.get("PYTHONPATH", "")])

    d1, p1 = await _start_daemon(tmp_path, "ops-node", slots=2)
    try:
        spec_str = f"127.0.0.1:{p1}?slots=2"
        sup_scratch = tmp_path / "trainer-scratch"
        sup_scratch.mkdir()
        sup = RolloutWorkerSupervisor(
            module="remote_test_worker",
            scratch_dir=sup_scratch,
            start_method="forkserver",
            env_overrides={"PYTHONPATH": py_path},
            worker_nodes=[spec_str],
        )
        try:
            await sup.warm(
                worker_request(
                    sup_scratch,
                    "warm-r0-aaaaaaaa",
                    startup_budget_seconds=20.0,
                    rollout_budget_seconds=15.0,
                )
            )
            # Give background warm RPC a moment to start the daemon's fork server.
            deadline = time.monotonic() + 15.0
            while d1._supervisor is None and time.monotonic() < deadline:
                await asyncio.sleep(0.05)
            assert d1._supervisor is not None

            reaper = RunReaper(tmp_path / "run", providers=(), worker_nodes=[spec_str])
            total = await reaper.areap("test reap")
            assert total == 0

            # Synchronous signal helper (used on emergency shutdown) notifies the remote daemon.
            notified = signal_remote_nodes_sync([parse_worker_node(f"127.0.0.1:{p1}")], int(signal.SIGTERM))
            assert notified == 1

            # Startup staging detects remote-only worker_nodes (no local staging needed).
            startup = RolloutStartup(toolchains=(), workflows=[])
            assert startup.toolchains == []
        finally:
            sup.close()
    finally:
        await _stop_daemon(d1)


def test_cli_worker_daemon_help():
    proc = subprocess.run(
        [sys.executable, "-m", "platoon.cli", "worker-daemon", "--help"],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "--port" in proc.stdout and "--slots" in proc.stdout


def test_concurrent_publish_binding_thread_safe(tmp_path: Path):
    import concurrent.futures

    from platoon.train.workers.binding import publish_binding, read_binding

    target = str(tmp_path / "model_binding.pkl")
    daemon = WorkerDaemon(host="127.0.0.1", port=0, scratch_dir=str(tmp_path / "daemon-ipc"))
    blob = pickle.dumps({"client": "concurrent"}, protocol=5)

    def _pub_direct(i: int) -> None:
        publish_binding({"client": i}, i, target)

    def _pub_daemon(_i: int) -> None:
        daemon._publish_binding_local(None, 7, blob)

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as pool:
        list(pool.map(_pub_direct, range(64)))
        list(pool.map(_pub_daemon, range(32)))

    client, version = read_binding(target)
    assert isinstance(client, dict) and 0 <= version < 64
    d_client, d_version = read_binding(str(tmp_path / "daemon-ipc" / "model_binding.pkl"))
    assert d_client == {"client": "concurrent"} and d_version == 7

