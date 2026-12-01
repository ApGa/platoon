"""Tests for the gVisor sandbox provider (``provider: gvisor``) and gVisor pod services on Singularity/enroot."""

from __future__ import annotations

import dataclasses
import sys
import types
from pathlib import Path
from typing import Any

import pytest

from platoon.sandbox import (
    SandboxSpec,
    ServiceSpec,
    StackSpec,
    file_owners_refusal,
    get_provider,
    network_none_refusal,
    privilege_refusal,
    provider_unavailable,
    root_refusal,
    rootfs_layout_refusal,
    stack_refusal,
)
from platoon.sandbox.gvisor import GvisorProvider, gvisor_options
from platoon.sandbox.hpc import HpcProvider
from platoon.sandbox.hpc_stacks import pods_refusal
from platoon.sandbox.stacks import EXTERNALS, STACKS


@pytest.mark.parametrize(
    ("bad", "match"),
    [
        ({"gpu": "nv"}, "does not pass host GPUs"),
        ({"gpus": "all"}, "does not pass host GPUs"),
        ({"cgroup_limits": True}, "applies no host cgroup limits"),
        ({"fakeroot": True}, "without --fakeroot"),
        ({"allow_network_none": False}, "always isolates network: none"),
    ],
)
def test_gvisor_options_refuses_unsupported_options(bad: dict[str, Any], match: str):
    with pytest.raises(ValueError, match=match):
        gvisor_options(bad)


def test_gvisor_options_strips_benign_shared_defaults_and_passes_gvisor_options():
    block = {
        "scratch_root": "/scratch",
        "image_cache": "/cache",
        "images": "enroot",
        "platform": "systrap",
        "net_raw": True,
        "guest_cgroups": "v2",
        "overlay_size_mb": 2048,
        "gpu": None,
        "gpus": None,
        "cgroup_limits": False,
        "fakeroot": False,
        "allow_network_none": True,
        "stop_grace_s": 5.0,
        "rootfs_layout": "fuse-overlay",
        "rootfs_templates": True,
    }
    assert gvisor_options(block) == {
        "scratch_root": "/scratch",
        "image_cache": "/cache",
        "images": "enroot",
        "platform": "systrap",
        "net_raw": True,
        "guest_cgroups": "v2",
        "overlay_size_mb": 2048,
    }


def test_gvisor_provider_refusals_and_availability(tmp_path: Path, monkeypatch):
    assert network_none_refusal("gvisor", {}) is None
    assert rootfs_layout_refusal("gvisor", {"rootfs_layout": "fuse-overlay"}) is None
    assert root_refusal("gvisor", {}) is None
    assert "does not apply file owners manifests" in (file_owners_refusal("gvisor", {}) or "")
    assert "single sandboxes" in (stack_refusal("gvisor", {}) or "")
    assert "gives no service such privileges" in (privilege_refusal("gvisor", {}) or "")

    # Unavailable when runsc is missing from PATH, available once present.
    monkeypatch.setitem(sys.modules, "hpc_sandbox", types.ModuleType("hpc_sandbox"))
    empty = tmp_path / "empty-bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))
    assert "runsc" in (provider_unavailable("gvisor", {}) or "")
    runsc = empty / "runsc"
    runsc.write_text("#!/bin/sh\n")
    runsc.chmod(0o755)
    assert provider_unavailable("gvisor", {}) is None


def test_published_gvisor_provider_builds_with_expected_capabilities(tmp_path: Path):
    hpc_sandbox = pytest.importorskip("hpc_sandbox")
    if not hasattr(hpc_sandbox, "GvisorProvider"):
        pytest.skip("installed hpc-sandbox has no GvisorProvider")

    provider = get_provider(
        "gvisor",
        scratch_root=str(tmp_path),
        image_cache=str(tmp_path / "cache"),
        platform="systrap",
        net_raw=True,
        guest_cgroups="v2",
        overlay_size_mb=512,
        allow_network_none=True,
        rootfs_layout="fuse-overlay",
    )
    assert isinstance(provider, GvisorProvider)
    assert provider.capabilities == frozenset({"snapshot", "isolation", "network_none", "routes", "host_loopback"})
    assert provider.inner.platform == "systrap"
    assert provider.inner.net_raw is True
    assert provider.inner.guest_cgroups == "v2"
    assert provider.inner.overlay_size_mb == 512
    assert provider.inner.host_uds == "open"

    disabled_uds = get_provider(
        "gvisor",
        scratch_root=str(tmp_path),
        image_cache=str(tmp_path / "cache"),
        host_uds=None,
    )
    assert isinstance(disabled_uds, GvisorProvider)
    assert disabled_uds.inner.host_uds is None


def test_singularity_and_enroot_privilege_refusal_with_gvisor_option(tmp_path: Path, monkeypatch):
    pytest.importorskip("hpc_sandbox")
    empty = tmp_path / "bin"
    empty.mkdir()
    monkeypatch.setenv("PATH", str(empty))

    # Without gvisor option, neither grants privileges.
    assert privilege_refusal("singularity", {}) is not None
    assert privilege_refusal("enroot", {}) is not None
    # With gvisor: true, requires runsc on PATH.
    assert "runsc" in (privilege_refusal("singularity", {"gvisor": True}) or "")
    assert "runsc" in (privilege_refusal("enroot", {"gvisor": {"platform": "systrap"}}) or "")

    runsc = empty / "runsc"
    runsc.write_text("#!/bin/sh\n")
    runsc.chmod(0o755)
    assert privilege_refusal("singularity", {"gvisor": True}) is None
    assert privilege_refusal("enroot", {"gvisor": {"platform": "systrap"}}) is None


@pytest.mark.parametrize("provider_name", ["singularity", "enroot"])
def test_published_pod_provider_with_gvisor_option_grants_privileged_capability(tmp_path: Path, provider_name: str):
    hpc_sandbox = pytest.importorskip("hpc_sandbox")
    if not hasattr(hpc_sandbox, "GvisorProvider"):
        pytest.skip("installed hpc-sandbox has no GvisorProvider")

    provider = get_provider(
        provider_name,
        scratch_root=str(tmp_path),
        image_cache=str(tmp_path / "cache"),
        gvisor={"platform": "systrap", "net_raw": True},
    )
    assert isinstance(provider, HpcProvider)
    assert isinstance(provider.inner.gvisor, hpc_sandbox.GvisorProvider)
    assert provider.inner.gvisor.scratch_root == tmp_path
    assert provider.inner.gvisor.image_cache == tmp_path / "cache"
    assert provider.inner.gvisor.net_raw is True
    assert provider.options["gvisor"] == {"platform": "systrap", "net_raw": True}
    if pods_refusal(provider.name, provider.inner_class) is None:
        assert {STACKS, EXTERNALS, "privileged"} <= provider.capabilities


@pytest.mark.asyncio
async def test_pod_stack_routes_privileged_service_to_gvisor_runtime(tmp_path: Path, monkeypatch):
    """When a Singularity/enroot provider has ``gvisor`` configured, a stack service with ``privileged=True`` or
    ``cap_add`` is launched with ``runtime='gvisor'`` and ``run_as='root'``."""

    started_services: list[Any] = []

    @dataclasses.dataclass
    class FakeMount:
        source: str
        target: str
        read_only: bool = True

    @dataclasses.dataclass
    class FakeSandboxSpec:
        image: str
        workdir: str = "/app"
        env: dict[str, str] = dataclasses.field(default_factory=dict)
        mounts: list[Any] = dataclasses.field(default_factory=list)
        network: str = "none"
        cpus: int | None = None
        memory_mb: int | None = None
        labels: dict[str, str] = dataclasses.field(default_factory=dict)
        file_owners: str | None = None

    @dataclasses.dataclass
    class FakePodSpec:
        network: str = "egress"
        users: str = "single"
        labels: dict[str, str] = dataclasses.field(default_factory=dict)
        upstreams: dict[str, str] = dataclasses.field(default_factory=dict)
        hosts: list[str] = dataclasses.field(default_factory=list)
        upstream_ports: dict[str, int] = dataclasses.field(default_factory=dict)
        exposes: list[int] = dataclasses.field(default_factory=list)

    @dataclasses.dataclass
    class FakeServiceSpec:
        name: str
        sandbox: Any
        command: list[str] | None = None
        shm_mb: int | None = None
        ulimits: dict[str, tuple[int, int]] = dataclasses.field(default_factory=dict)
        run_as: str = "root"
        runtime: str | None = None

    class FakeInnerSandbox:
        def __init__(self, sid: str) -> None:
            self.id = sid
            self.exit_status = None

        async def exec(self, cmd, **kwargs):
            return types.SimpleNamespace(exit_code=0, stdout="", stderr="", timed_out=False)

        async def stop(self):
            pass

    class FakePod:
        def __init__(self, path: Path) -> None:
            self.id = "pod-1"
            self.path = path
            self.routes: dict[str, str] = {}

        async def start_service(self, spec: FakeServiceSpec):
            started_services.append(spec)
            return FakeInnerSandbox(f"svc-{spec.name}")

        async def health(self, name: str) -> str:
            return "running"

        async def logs(self, name: str) -> str:
            return ""

        async def expose(self, port: int) -> str:
            return str(self.path / f"{port}.sock")

        async def stop(self) -> None:
            pass

    class FakeGvisorProvider:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.capabilities = frozenset({"snapshot", "isolation", "network_none"})

    class FakeSingularityProvider:
        service_type = types.SimpleNamespace(run_modes=("root", "caller"))

        def __init__(self, *, gvisor=None, **kwargs):
            self.gvisor = gvisor
            self.kwargs = kwargs
            self.capabilities = frozenset({"snapshot", "isolation", "pods"})

        async def map_subordinate_ids(self) -> None:
            pass

        async def start_pod(self, pod_spec):
            pod_dir = tmp_path / "pod-1"
            pod_dir.mkdir(exist_ok=True)
            return FakePod(pod_dir)

    fake_mod = types.ModuleType("hpc_sandbox")
    fake_mod.Mount = FakeMount
    fake_mod.SandboxSpec = FakeSandboxSpec
    fake_mod.PodSpec = FakePodSpec
    fake_mod.ServiceSpec = FakeServiceSpec
    fake_mod.SessionPod = FakePod
    fake_mod.GvisorProvider = FakeGvisorProvider
    fake_mod.SingularityProvider = FakeSingularityProvider
    fake_mod.SandboxError = RuntimeError
    fake_mod.SandboxStartError = RuntimeError

    monkeypatch.setitem(sys.modules, "hpc_sandbox", fake_mod)
    monkeypatch.setattr("platoon.sandbox.hpc_stacks.nesting_refusal", lambda: None)

    provider = get_provider("singularity", scratch_root=str(tmp_path), gvisor=True)
    assert "privileged" in provider.capabilities

    stack = await provider.start_stack(
        StackSpec(
            services={
                "main": ServiceSpec(sandbox=SandboxSpec(image="main.sif")),
                "judge": ServiceSpec(
                    sandbox=SandboxSpec(image="judge.sif"),
                    command=["judge-server"],
                    privileged=True,
                ),
            }
        )
    )
    try:
        by_name = {svc.name: svc for svc in started_services}
        assert by_name["main"].runtime is None
        assert by_name["judge"].runtime == "gvisor"
        assert by_name["judge"].run_as == "root"
    finally:
        await stack.stop()
