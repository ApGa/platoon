"""The gVisor provider: rootless gVisor (``runsc``) sandboxes through ``hpc-sandbox``.

An adapter over ``hpc_sandbox.GvisorProvider`` (:mod:`platoon.sandbox.hpc`): each sandbox's processes run on gVisor's
own kernel (the Sentry), a process of yours on the host.  Root in a gVisor sandbox holds every capability towards the
Sentry (it can switch users, mount filesystems, create namespaces, trace processes and run nested Docker) while nothing
reaches the host's kernel, without ``--fakeroot`` or subordinate ids.

Its options pass through to ``hpc_sandbox.GvisorProvider`` (``binary``, ``scratch_root``, ``image_cache``, ``images``:
``"sif"``, ``"enroot"`` or ``"oci"`` with hpc-sandbox 0.8, ``platform``, ``host_uds``, ``net_raw``,
``guest_cgroups``, ``overlay_size_mb``, ``bind_resolv_conf``, ``extra_start_args``, ...).  Every sandbox uses gVisor's
built-in overlay (``--overlay2``) and supports ``network: none`` without site permission.

Standalone ``gvisor`` starts single sandboxes only; for multi-container stacks whose services need privileges
(``privileged: true`` or ``cap_add``), configure ``gvisor: true`` (or a mapping of gVisor options) on the
``singularity`` or ``enroot`` provider instead (:mod:`platoon.sandbox.hpc_stacks`).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from platoon.sandbox.hpc import HpcProvider

# Options from Singularity/Enroot provider_options blocks that gVisor has no use for and silently drops when benign.
_IGNORED = ("stop_grace_s", "rootfs_layout", "rootfs_templates")


def gvisor_options(options: Mapping[str, Any]) -> dict[str, Any]:
    """``hpc_sandbox.GvisorProvider`` options for a ``provider_options`` block.

    Refuses options gVisor cannot honor (host GPUs, host cgroup limits, Singularity's ``fakeroot``, and
    ``allow_network_none: false``), ignores benign Singularity/Enroot no-ops (``stop_grace_s``, ``rootfs_layout``,
    ``rootfs_templates``, ``allow_network_none: true``, false/None flags), and passes all gVisor options through.
    """

    translated = dict(options)
    if translated.get("gpu") or translated.get("gpus"):
        raise ValueError("The gvisor provider does not pass host GPUs; leave gpu/gpus unset")
    translated.pop("gpu", None)
    translated.pop("gpus", None)
    if translated.get("cgroup_limits"):
        raise ValueError("The gvisor provider applies no host cgroup limits; leave cgroup_limits false")
    translated.pop("cgroup_limits", None)
    if translated.get("fakeroot"):
        raise ValueError(
            "The gvisor provider runs as root inside gVisor's Sentry without --fakeroot; leave fakeroot false"
        )
    translated.pop("fakeroot", None)
    if translated.get("allow_network_none") is False:
        raise ValueError("The gvisor provider always isolates network: none; leave allow_network_none unset or true")
    translated.pop("allow_network_none", None)
    for key in _IGNORED:
        translated.pop(key, None)
    return translated


class GvisorProvider(HpcProvider):
    name = "gvisor"
    inner_class = "GvisorProvider"
    executables = ("runsc",)

    def __init__(self, **options: Any) -> None:
        translated = gvisor_options(options)
        # Allow network="none" sandboxes to connect to bind-mounted host Unix sockets (gateway and egress routes)
        # unless the caller explicitly configures host_uds.
        if "host_uds" not in translated:
            translated["host_uds"] = "open"
        super().__init__(**translated)

    @classmethod
    def network_none_refusal(cls, options: Mapping[str, Any]) -> str | None:
        """gVisor always isolates ``network: none`` via rootless ``runsc --network=none``."""

        return None

    @classmethod
    def rootfs_layout_refusal(cls, options: Mapping[str, Any]) -> str | None:
        """gVisor always runs over its built-in ``--overlay2`` rootfs."""

        return None

    @classmethod
    def root_refusal(cls, options: Mapping[str, Any]) -> str | None:
        """Root in a gVisor sandbox holds full capabilities inside the Sentry and can switch users without
        ``--fakeroot`` or subordinate ids (:func:`platoon.sandbox.root_refusal`)."""

        return None

    @classmethod
    def file_owners_refusal(cls, options: Mapping[str, Any]) -> str | None:
        """hpc-sandbox's GvisorProvider does not apply file owners manifests yet."""

        return (
            "the gvisor provider does not apply file owners manifests yet: root in a gVisor sandbox can give its "
            "files to other users itself"
        )

    @classmethod
    def stack_refusal(cls, options: Mapping[str, Any]) -> str | None:
        """Standalone ``gvisor`` starts single sandboxes only; use ``singularity`` or ``enroot`` with ``gvisor``
        configured for multi-container stacks."""

        return (
            "the gvisor provider starts single sandboxes, not multi-container stacks; use singularity or enroot "
            "(with gvisor: true in provider_options for privileged services)"
        )


__all__ = ["GvisorProvider", "gvisor_options"]
