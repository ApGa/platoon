"""Providers over the ``hpc-sandbox`` package: rootless HPC sandboxes on Singularity/Apptainer or enroot.

``hpc_sandbox`` mirrors :mod:`platoon.sandbox.base` without importing platoon: its ``SandboxSpec``, ``Mount``,
``ExecResult``, ``SandboxSnapshot``, ``DownloadReport`` and ``DroppedLink`` have the same fields, which the adapter
translates one by one, and its ``CWD_ERROR_*`` constants the same values.
The package is imported only when a provider is built (the ``hpc`` extra: ``pip install 'platoon[hpc]'``, or
``uv sync`` with ``--extra hpc`` among the extras it is given in a platoon checkout), and the provider's options
(``scratch_root``, ``image_cache``, ...) pass through to the ``hpc_sandbox`` provider it wraps.  An adapter takes
its capabilities from that provider, refuses to restore another provider's snapshot, and, as the other providers
do, deletes the snapshots a sandbox took when that sandbox stops (when the inner provider can).  Errors pass
through as they are: a failure of the sandbox rather than of the command raises ``hpc_sandbox.SandboxError``
(``SandboxLostError`` when the container died) instead of returning an exit status, and so does a command that never
started for a reason of the sandbox's own.  A command whose working directory (the spec's ``workdir`` when ``exec``
gets no ``cwd``) is gone or cannot be entered fails as the command's own failure, as with ``docker exec``: exit
status 126 with hpc-sandbox's line on stderr (:func:`platoon.sandbox.base.cwd_error`), and nothing falls back to
another directory.  ``upload`` and ``download`` run from ``/``, so absolute paths still transfer once the workdir is
gone.  ``download`` returns what it left out (:class:`~platoon.sandbox.base.DownloadReport`): hpc-sandbox copies no
symlink that could lead out of the copy, no owner and no setuid, setgid or sticky bit.  Harbor grading checks the
workdir with a command run in ``/`` and scores an attempt whose agents removed it 0 rather than run its tests
(:mod:`platoon.envs.harbor.session`).

Of its provider's capabilities, an adapter keeps those of platoon's contract
(:data:`platoon.sandbox.base.CAPABILITIES`), and adds ``routes`` and ``host_loopback``: it implements the routes, and
its sandboxes run on this node.  It also declares ``stacks`` where hpc-sandbox's ``pods`` can run them: it starts each
stack as a pod (:mod:`platoon.sandbox.hpc_stacks`), with hpc-sandbox 0.5 and on a node that nests user namespaces.

hpc-sandbox extracts every image as your user, which loses the owners the image gives its files
(:attr:`HpcProvider.loses_file_owners`).  A spec's ``file_owners``, the image's owner manifest, passes to an
hpc-sandbox that applies one (0.5 on, in ``fakeroot`` sandboxes); an older one refuses such a spec when it starts
(:func:`file_owners_refusal`).

A string command runs through ``bash -c``, as :mod:`platoon.sandbox.base` says and the other providers do, not through
hpc-sandbox's ``/bin/sh -c``: the ``bash`` tool of a Harbor task then takes bash syntax (``[[ ]]``, ``source``,
``set -o pipefail``) on every provider, and an image without bash runs only argv commands.

The adapter implements what hpc-sandbox leaves to its caller: routes to Unix-socket upstreams from a sandbox
without a network (a bind of the socket's directory plus a forwarder on port 18080 of the sandbox's own loopback,
:mod:`platoon.sandbox.routes`), this process's labels on every sandbox and pod, and reaping by label
(:meth:`HpcProvider.reap`, hpc-sandbox's janitor: it stops the sessions and pods whose owner process is gone).  A start
that its caller gives up runs to its end all the same, and the sandbox it started is stopped then, as a cleanup of the
rollout's: cancelled while the runtime makes the container, hpc-sandbox would kill the runtime's command midway, and its
own rollback can then fail to stop the half-made container (Singularity's instance, whose PID file it has not written
yet), which would run on.

:mod:`platoon.sandbox.singularity` and :mod:`platoon.sandbox.enroot` name the two providers.
"""

from __future__ import annotations

import asyncio
import dataclasses
import importlib
import logging
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any, ClassVar, Protocol

from platoon.sandbox import cleanup
from platoon.sandbox._processes import kill_other_processes, own_processes
from platoon.sandbox.base import CAPABILITIES, DownloadReport, DroppedLink, ExecResult, SandboxSnapshot, SandboxSpec
from platoon.sandbox.hpc_stacks import pods_refusal, start_pod_stack
from platoon.sandbox.routes import SandboxRoutes
from platoon.sandbox.stacks import EXTERNALS, STACKS, DrivenStack, StackSpec
from platoon.utils.stopping import let_finish

logger = logging.getLogger(__name__)


def import_hpc_sandbox(provider: str) -> Any:
    """The ``hpc_sandbox`` package, or an ImportError that says how to install it."""

    try:
        return importlib.import_module("hpc_sandbox")
    except ImportError as exc:
        raise ImportError(
            f"The {provider} provider needs the hpc-sandbox package: install the hpc extra, e.g. pip install "
            "'platoon[hpc]', or in a platoon checkout uv sync --extra tinker --extra ors --extra hpc (uv sync removes "
            "the extras it is not given)"
        ) from exc


class Routes(Protocol):
    """What gives a sandbox its routes: :class:`~platoon.sandbox.routes.SandboxRoutes`, or a pod's
    (:mod:`platoon.sandbox.hpc_stacks`)."""

    @property
    def routes(self) -> dict[str, str]: ...

    async def ensure(self, sandbox: Any) -> dict[str, str]: ...


# Why an hpc-sandbox without SandboxSpec.file_owners cannot give a sandbox's files the owners its image gives them.
NO_FILE_OWNERS = (
    "the installed hpc-sandbox cannot give a sandbox's files the owners its image gives them "
    "(SandboxSpec.file_owners): it extracts every image as your user, so the users a task names would find root's "
    "files where Docker gives them their own. Install hpc-sandbox 0.5, whose fakeroot sandboxes apply an image's "
    "owner manifest"
)


def file_owners_refusal() -> str | None:
    """Why the installed hpc-sandbox cannot apply an image's owner manifest (``SandboxSpec.file_owners``, 0.5 on);
    None when it can, or when no hpc-sandbox is installed (building a provider says so)."""

    try:
        spec = importlib.import_module("hpc_sandbox").SandboxSpec
        takes = "file_owners" in {field.name for field in dataclasses.fields(spec)}
    except (ImportError, AttributeError, TypeError):
        return None
    return None if takes else NO_FILE_OWNERS


class HpcSandbox:
    """A sandbox of an :class:`HpcProvider`, over the ``hpc_sandbox`` sandbox the provider started (or a service of
    one of its pods).

    Both runtimes give a sandbox its own PID namespace (Singularity only where the site allows PID namespaces), in
    which hpc-sandbox keeps the container alive with processes of its own before any command runs: Singularity's
    ``sinit``, the instance's keep-alive startscript and its ``sleep``; enroot's keep-alive loop as the namespace's
    init and its ``sleep``.  The adapter lists them when the sandbox starts, before its routes' forwarders, and
    :meth:`kill_processes` kills every other process from inside the sandbox (:mod:`platoon.sandbox._processes`),
    but those :meth:`keep_processes` keeps and their descendants, or refuses to in a sandbox that shares platoon's PID
    namespace.
    """

    def __init__(self, provider: HpcProvider, inner: Any, *, routes: Routes | None = None) -> None:
        self.id: str = inner.id
        self._provider = provider
        self._inner = inner
        self._snapshots: list[Any] = []
        self._routes = routes
        self._token: int | None = None
        self._own_processes: frozenset[str] | None = None
        self._kept: frozenset[str] = frozenset()  # what kill_processes spares too, with descendants (keep_processes)

    @property
    def routes(self) -> dict[str, str]:
        """Upstream name -> the URL a process in the sandbox calls (:mod:`platoon.sandbox.routes`)."""

        return self._routes.routes if self._routes is not None else {}

    async def ensure_routes(self) -> dict[str, str]:
        """Start again any route forwarder that is gone; returns :attr:`routes`."""

        return await self._routes.ensure(self) if self._routes is not None else {}

    async def exec(
        self,
        cmd: str | list[str],
        *,
        timeout_s: float | None = None,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        # platoon's contract runs a string through bash, as docker and the process provider do; hpc-sandbox's own
        # string runs through /bin/sh, which is dash in Debian and Ubuntu images and rejects bash's syntax.
        argv = ["bash", "-c", cmd] if isinstance(cmd, str) else cmd
        result = await self._inner.exec(argv, timeout_s=timeout_s, env=env, cwd=cwd, stdin=stdin)
        return ExecResult(
            exit_code=result.exit_code, stdout=result.stdout, stderr=result.stderr, timed_out=result.timed_out
        )

    async def upload(self, src: str | Path, dst: str) -> None:
        await self._inner.upload(src, dst)

    async def download(self, src: str, dst: str | Path) -> DownloadReport | None:
        report = await self._inner.download(src, dst)
        if report is None:
            return None
        return DownloadReport(
            dropped_links=[DroppedLink(link.path, link.target, link.reason) for link in report.dropped_links],
            dropped_total=report.dropped_total,
        )

    async def record_own_processes(self) -> None:
        """List what runs in the sandbox now as its own, which :meth:`kill_processes` spares: once it started, before
        any command runs."""

        self._own_processes = await own_processes(self)

    def keep_processes(self, entries: Iterable[str]) -> None:
        """Spare the processes ``entries`` ("<pid>:<start time>" in the sandbox) and their descendants from
        :meth:`kill_processes`."""

        self._kept = self._kept | frozenset(entries)

    async def kill_processes(self) -> None:
        await kill_other_processes(self, self._own_processes, self._kept)

    async def snapshot(self) -> SandboxSnapshot:
        snapshot = await self._inner.snapshot()
        self._snapshots.append(snapshot)
        return SandboxSnapshot(
            id=snapshot.id,
            provider=snapshot.provider,
            path=snapshot.path,
            image=snapshot.image,
            metadata=dict(snapshot.metadata),
        )

    async def stop(self) -> None:
        await self._inner.stop()
        while self._snapshots:
            await self._provider.delete_inner_snapshot(self._snapshots.pop())
        cleanup.unregister(self._token)
        self._token = None


class HpcProvider:
    """A :class:`~platoon.sandbox.base.SandboxProvider` over ``hpc_sandbox.<inner_class>(**options)``.

    Subclasses set ``name``, the provider name that snapshots carry, and ``inner_class``.
    """

    name: ClassVar[str]
    inner_class: ClassVar[str]
    # A rootless container per sandbox: a site profile may choose it (platoon.site).
    isolates: ClassVar[bool] = True
    # The runtime executables a node needs, any one of them, unless the options name one (``binary``).
    executables: ClassVar[tuple[str, ...]] = ()
    # It extracts every image as one user: a sandbox's files keep the owners the image gives them only through the
    # image's owner manifest (SandboxSpec.file_owners).
    loses_file_owners: ClassVar[bool] = True

    @classmethod
    def unavailable(cls, options: Mapping[str, Any]) -> str | None:
        """Why this host cannot run the provider built with ``options``: no hpc-sandbox package, or no runtime
        executable on PATH; None otherwise.  Read without building the provider."""

        try:
            import_hpc_sandbox(cls.name)
        except ImportError as exc:
            return str(exc)
        wanted = [str(options["binary"])] if options.get("binary") else list(cls.executables)
        if wanted and not any(shutil.which(binary) for binary in wanted):
            return f"no {' or '.join(wanted)} executable is on PATH"
        return None

    def __init__(self, **options: Any) -> None:
        self.hpc_sandbox = import_hpc_sandbox(self.name)  # the package it adapts
        self.options = dict(options)  # as hpc-sandbox's provider takes them: what reaping rebuilds it from
        inner_options = _build_inner_options(self.hpc_sandbox, self.inner_class, options)
        self.inner = getattr(self.hpc_sandbox, self.inner_class)(**inner_options)
        # Of the inner provider's capabilities, those of platoon's contract, and the adapter's own: the runtimes run a
        # sandbox on this node, in this host's network namespace unless it has none of its own, and stacks as pods
        # where hpc-sandbox's pods can run them, which reach node services through their relays.
        inner = frozenset(self.inner.capabilities) & CAPABILITIES
        pods = "pods" in self.inner.capabilities and pods_refusal(self.name, self.inner_class) is None
        stacks = {STACKS, EXTERNALS} if pods else set()
        privileged = {"privileged"} if pods and _has_gvisor_services(self.hpc_sandbox, self.inner) else set()
        self.capabilities: frozenset[str] = inner | {"routes", "host_loopback"} | stacks | privileged

    @classmethod
    def network_none_refusal(cls, options: Mapping[str, Any]) -> str | None:
        """Why a provider built with ``options`` would refuse a sandbox without a network, or None.  hpc-sandbox
        refuses one wherever its provider lacks the ``network_none`` capability; a subclass whose options decide
        that says so here (:func:`platoon.sandbox.network_none_refusal`)."""

        return None

    @classmethod
    def rootfs_layout_refusal(cls, options: Mapping[str, Any]) -> str | None:
        """Why a provider built with ``options`` could not give its sandboxes the root filesystem layout they ask
        for, or None (:func:`platoon.sandbox.rootfs_layout_refusal`); a subclass with layouts says so here."""

        return None

    @classmethod
    def root_refusal(cls, options: Mapping[str, Any]) -> str | None:
        """Why a provider built with ``options`` could not run a sandbox's commands as root with other users to
        switch to, or None (:func:`platoon.sandbox.root_refusal`); each subclass says so for its runtime."""

        return None

    @classmethod
    def file_owners_refusal(cls, options: Mapping[str, Any]) -> str | None:
        """Why a provider built with ``options`` could not apply an image's owner manifest
        (:func:`platoon.sandbox.file_owners_refusal`): an hpc-sandbox before 0.5."""

        return file_owners_refusal()

    @classmethod
    def stack_refusal(cls, options: Mapping[str, Any]) -> str | None:
        """Why a provider built with ``options`` would start no stack (:func:`platoon.sandbox.stack_refusal`): an
        hpc-sandbox without the pods it starts them as, or a node where pods cannot run
        (:func:`platoon.sandbox.hpc_stacks.pods_refusal`)."""

        return pods_refusal(cls.name, cls.inner_class)

    @classmethod
    def privilege_refusal(cls, options: Mapping[str, Any]) -> str | None:
        """Why a provider built with ``options`` would not give a stack's services privileges
        (:func:`platoon.sandbox.privilege_refusal`): Singularity and enroot pods run privileged services in gVisor
        when ``provider_options.gvisor`` is set (hpc-sandbox 0.7 on, with ``runsc`` on PATH)."""

        gvisor_opt = options.get("gvisor")
        if not gvisor_opt or cls.inner_class == "GvisorProvider":
            return f"the {cls.name!r} sandbox provider gives no service such privileges (the docker provider does)"
        try:
            hpc_sandbox = importlib.import_module("hpc_sandbox")
        except ImportError:
            return None
        spec_cls = getattr(hpc_sandbox, "ServiceSpec", None)
        fields = {f.name for f in dataclasses.fields(spec_cls)} if dataclasses.is_dataclass(spec_cls) else set()
        if "runtime" not in fields:
            return (
                f"the {cls.name!r} provider needs hpc-sandbox 0.7 or later to run privileged pod services under gVisor"
            )
        binary = str(gvisor_opt["binary"]) if isinstance(gvisor_opt, Mapping) and gvisor_opt.get("binary") else "runsc"
        if shutil.which(binary) is None:
            return f"the {cls.name!r} provider's gvisor pod services need {binary!r} on PATH"
        return None

    async def start(self, spec: SandboxSpec) -> HpcSandbox:
        return await self._open(spec, lambda inner_spec: self.inner.start(inner_spec))

    async def start_stack(self, spec: StackSpec) -> DrivenStack:
        """Start a stack as an hpc-sandbox pod (:mod:`platoon.sandbox.hpc_stacks`); ``ValueError`` where pods
        cannot run it."""

        if STACKS not in self.capabilities:
            raise ValueError(self.stack_refusal(self.options) or f"the {self.name} provider runs no stacks here")
        return await start_pod_stack(self, spec)

    async def restore(self, snapshot: SandboxSnapshot, spec: SandboxSpec) -> HpcSandbox:
        if snapshot.provider != self.name:
            raise ValueError(
                f"The {self.name} provider cannot restore snapshot {snapshot.id}, which the {snapshot.provider!r} "
                "provider took"
            )
        inner_snapshot = self.hpc_sandbox.SandboxSnapshot(
            id=snapshot.id,
            provider=snapshot.provider,
            path=snapshot.path,
            image=snapshot.image,
            metadata=dict(snapshot.metadata),
        )
        return await self._open(spec, lambda inner_spec: self.inner.restore(inner_snapshot, inner_spec))

    async def reap(self, labels: Mapping[str, str]) -> int:
        """Stop this provider's sandboxes and pods whose labels include ``labels``, and sweep the sessions and pods on
        this node that carry them and whose owner process is gone (hpc-sandbox's janitor); returns how many it
        stopped or removed.  What another live process holds is left alone."""

        if not labels:
            raise ValueError("Reaping needs labels: an empty set would select every abandoned session")
        reap = getattr(self.inner, "reap", None)
        if reap is None:
            return 0
        report = await reap(dict(labels))
        for error in getattr(report, "errors", ()):
            logger.warning("Reaping %s sandboxes labelled %s: %s", self.name, dict(labels), error)
        reaped = {*getattr(report, "stopped", ()), *getattr(report, "removed", ())}
        if reaped:
            logger.info("Reaped %d %s sandbox(es) labelled %s", len(reaped), self.name, dict(labels))
        return len(reaped)

    async def _open(self, spec: SandboxSpec, start: Any) -> HpcSandbox:
        routes = SandboxRoutes(spec, own_network=True)
        labels = {**spec.labels, **cleanup.labels()}
        inner_spec = self.inner_spec(spec, routes=routes, labels=labels)
        token = cleanup.register(provider=cleanup.provider_ref(self), options=self.options, labels=labels)
        # hpc-sandbox's start runs to its end whatever its caller does: cancelled while the runtime makes the
        # container, it would kill the runtime's command midway, which can leave a container that hpc-sandbox's own
        # rollback cannot prove is the sandbox's, and so leaves running.  A start given up meanwhile stops what it
        # started once it is done, a cleanup of the rollout's own (platoon.utils.stopping.let_finish).
        starting = let_finish(asyncio.ensure_future(start(inner_spec)))
        try:
            inner = await asyncio.shield(starting)
        except BaseException:
            if starting.done() and (starting.cancelled() or starting.exception() is not None):
                cleanup.unregister(token)  # it failed, having undone what it made
            else:  # given up while it runs, or in the very step in which it returned the sandbox: stopped once done
                let_finish(asyncio.ensure_future(_stop_once_started(starting, token)))
            raise
        sandbox = self.sandbox_for(inner, routes=routes)
        sandbox._token = token
        try:
            await sandbox.record_own_processes()  # before any route's forwarder starts
            await routes.start(sandbox)
        except BaseException:  # cancelled too: the sandbox must not outlive the start
            await asyncio.shield(sandbox.stop())
            raise
        cleanup.attach(token, sandbox)
        return sandbox

    def sandbox_for(self, inner: Any, *, routes: Routes | None = None) -> HpcSandbox:
        """``inner``, an ``hpc_sandbox`` sandbox or pod service this provider started, as one of its sandboxes."""

        return HpcSandbox(self, inner, routes=routes)

    async def delete_inner_snapshot(self, snapshot: Any) -> None:
        """Delete an ``hpc_sandbox`` snapshot; nothing when the inner provider cannot delete snapshots."""

        delete = getattr(self.inner, "delete_snapshot", None)
        if delete is not None:
            await delete(snapshot)

    def inner_spec(
        self, spec: SandboxSpec, *, routes: SandboxRoutes | None = None, labels: Mapping[str, str] | None = None
    ) -> Any:
        """``spec`` as an ``hpc_sandbox.SandboxSpec``, with the binds of ``routes`` and ``labels`` (default: its
        own)."""

        hpc_sandbox = self.hpc_sandbox
        mounts = [*spec.mounts, *(routes.mounts() if routes is not None else ())]
        owners: dict[str, str] = {}
        if spec.file_owners is not None:
            if (refusal := file_owners_refusal()) is not None:
                raise ValueError(refusal)
            owners["file_owners"] = spec.file_owners
        return hpc_sandbox.SandboxSpec(
            image=spec.image,
            workdir=spec.workdir,
            env=dict(spec.env),
            mounts=[hpc_sandbox.Mount(source=m.source, target=m.target, read_only=m.read_only) for m in mounts],
            network=spec.network,
            cpus=spec.cpus,
            memory_mb=spec.memory_mb,
            labels=dict(spec.labels if labels is None else labels),
            **owners,
        )


def _build_inner_options(hpc_sandbox: Any, inner_class: str, options: Mapping[str, Any]) -> dict[str, Any]:
    """Translate high-level adapter options (``gvisor: true | {...}`` on Singularity/enroot) into inner kwargs."""

    built = dict(options)
    if inner_class != "GvisorProvider" and "gvisor" in built:
        raw = built["gvisor"]
        if raw is False or raw is None:
            built.pop("gvisor")
        elif raw is True or isinstance(raw, Mapping):
            gvisor_opts = {} if raw is True else dict(raw)
            for inherited in ("scratch_root", "image_cache"):
                if inherited in options and inherited not in gvisor_opts:
                    gvisor_opts[inherited] = options[inherited]
            built["gvisor"] = hpc_sandbox.GvisorProvider(**gvisor_opts)
        elif not isinstance(raw, getattr(hpc_sandbox, "GvisorProvider", ())):
            raise ValueError(
                f"gvisor must be a bool, a mapping of GvisorProvider options, or a GvisorProvider, got {raw!r}"
            )
    return built


def _has_gvisor_services(hpc_sandbox: Any, inner: Any) -> bool:
    """Whether ``inner`` (a Singularity or enroot provider) can run privileged pod services under gVisor."""

    if getattr(inner, "gvisor", None) is None:
        return False
    spec_cls = getattr(hpc_sandbox, "ServiceSpec", None)
    fields = {f.name for f in dataclasses.fields(spec_cls)} if dataclasses.is_dataclass(spec_cls) else set()
    return "runtime" in fields


async def _stop_once_started(starting: asyncio.Future[Any], token: int) -> None:
    """Stop the sandbox of a start that its caller gave up, once that start is done, then forget its registration for
    cleanup (a stopping process reaps it until then)."""

    try:
        await asyncio.wait([starting])
        if not starting.cancelled() and starting.exception() is None:
            await starting.result().stop()
    except Exception:
        logger.warning("Cannot stop a sandbox whose start was given up", exc_info=True)
    finally:
        cleanup.unregister(token)


__all__ = ["NO_FILE_OWNERS", "HpcProvider", "HpcSandbox", "file_owners_refusal", "import_hpc_sandbox"]
