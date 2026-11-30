"""Network access policies for task sandboxes and Harbor phases.

Implements Harbor's ``network_mode`` / ``allowed_hosts`` schema (``public``, ``allowlist``, ``no-network``; exact
hostnames, leading ``*.wildcard`` hostnames, IPv4/IPv6 literals and strict CIDRs) and composes it with service-level
overrides (Harbor's ``extra_allowed_hosts`` and Verifiers-style ``blocked_hosts`` denylists).

Matching semantics:

* **Allowlist entries** follow Harbor's exact rules: bare hostnames match only that exact hostname, leading
  ``*.example.com`` wildcards match subdomains at any depth but *not* the apex ``example.com``, and IP/CIDR entries
  match literal or resolved IP addresses.  An ``allowlist`` with an empty ``allowed_hosts`` denies all egress.
* **Blocklist entries** follow standard domain-denylist semantics (matching Verifiers and ``/etc/hosts``/web-guard
  blocklists): bare domains match both the apex and all subdomains (``github.com`` blocks ``github.com`` and
  ``api.github.com``), leading ``*.example.com`` blocks subdomains only, and IP/CIDR entries block matching IPs.
  Denies always take precedence over allows.
* **SSRF / non-global IP protection**: unless ``allow_non_global=True`` or an explicit IP/CIDR entry in
  ``allowed_hosts`` matches the address, non-global IPs (loopback, RFC1918 private, link-local, multicast, reserved,
  unspecified) are refused by the egress proxy so host infrastructure (model gateway, training workers, cluster
  services) cannot be probed via DNS rebinding or direct IP literals.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from ipaddress import IPv4Address, IPv4Network, IPv6Address, IPv6Network, ip_address, ip_network
from pathlib import Path
from typing import Any, Literal, get_args

NetworkMode = Literal["public", "allowlist", "no-network"]
NETWORK_MODES: tuple[str, ...] = get_args(NetworkMode)

HostRuleKind = Literal[
    "hostname",
    "wildcard_hostname",
    "ipv4_address",
    "ipv6_address",
    "ipv4_cidr",
    "ipv6_cidr",
]

OverrideMode = Literal["task", "none", "public", "allowlist"]
OVERRIDE_MODES: tuple[str, ...] = get_args(OverrideMode)

_HOST_LABEL_RE = re.compile(r"^[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?$")
_INVALID_HOST_MESSAGE = (
    "{field} entries must be hostnames, leading '*.domain' wildcards, IP addresses, or strict IP CIDR ranges, "
    "not URLs, ports, or paths"
)


def _unwrap_ip(address: IPv4Address | IPv6Address) -> IPv4Address | IPv6Address:
    """Return the underlying IPv4 address for IPv4-mapped IPv6 addresses (``::ffff:a.b.c.d``)."""

    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        return address.ipv4_mapped
    return address


def _parse_ip(value: str) -> IPv4Address | IPv6Address | None:
    if "%" in value:
        return None
    try:
        return ip_address(value)
    except ValueError:
        return None


def _parse_network(value: str) -> IPv4Network | IPv6Network | None:
    if "%" in value or "/" not in value:
        return None
    try:
        return ip_network(value, strict=True)
    except ValueError:
        return None


def is_loopback_host(host: str) -> bool:
    """Whether ``host`` names loopback (``localhost``, ``*.localhost``, ``127.0.0.0/8``, ``::1``, ``::ffff:127/8``)."""

    normalized = host.strip().lower().rstrip(".")
    if normalized.startswith("[") and normalized.endswith("]"):
        normalized = normalized[1:-1]
    if normalized == "localhost" or normalized.endswith(".localhost"):
        return True
    parsed = _parse_ip(normalized)
    if parsed is None:
        return False
    return _unwrap_ip(parsed).is_loopback


def is_non_global_ip(value: str) -> bool:
    """Whether ``value`` parses as a non-globally-routable IP address (loopback, private, link-local, etc.)."""

    parsed = _parse_ip(value)
    if parsed is None:
        return False
    addr = _unwrap_ip(parsed)
    return not addr.is_global or addr.is_loopback or addr.is_private or addr.is_link_local or addr.is_multicast


def normalize_host_entry(raw: str, *, field_name: str = "allowed_hosts") -> str:
    """Validate and normalize one host/wildcard/IP/CIDR policy entry using Harbor's rules."""

    if not isinstance(raw, str):
        raise ValueError(f"{field_name} entries must be strings, got {raw!r}")
    host = raw.strip().lower().rstrip(".")
    if not host:
        raise ValueError(f"{field_name} entries must be non-empty hostnames, IPs, or CIDRs.")
    if "://" in host or "[" in host or "]" in host or any(ch.isspace() for ch in host):
        raise ValueError(f"{_INVALID_HOST_MESSAGE.format(field=field_name)}: got {raw!r}")
    if "/" in host:
        network = _parse_network(host)
        if network is None:
            raise ValueError(f"{_INVALID_HOST_MESSAGE.format(field=field_name)}: got {raw!r}")
        return network.compressed
    if ":" in host:
        address = _parse_ip(host)
        if address is None or address.version != 6:
            raise ValueError(f"{_INVALID_HOST_MESSAGE.format(field=field_name)}: got {raw!r}")
        return address.compressed
    if host.startswith("*."):
        suffix = host[2:]
        if not suffix:
            raise ValueError(f"{field_name} wildcard entries must include a hostname suffix: got {raw!r}")
        if _parse_ip(suffix) is not None:
            raise ValueError(
                f"{field_name} wildcard entries must target hostnames, not IP address literals: got {raw!r}"
            )
        target = suffix
    elif "*" in host:
        raise ValueError(f"{field_name} wildcard entries must use a leading '*.' prefix: got {raw!r}")
    else:
        parsed_v4 = _parse_ip(host)
        if parsed_v4 is not None and parsed_v4.version == 4:
            return parsed_v4.compressed
        target = host
    if len(target) > 253:
        raise ValueError(f"{field_name} hostname exceeds 253 characters: got {raw!r}")
    labels = target.split(".")
    if not all(_HOST_LABEL_RE.match(label) for label in labels):
        raise ValueError(
            f"{field_name} entries must be IP addresses, IP CIDR ranges, or valid hostnames or leading wildcard "
            f"patterns containing only letters, digits, hyphens, and dots: got {raw!r}"
        )
    return host


def normalize_host_entries(
    hosts: Sequence[str] | None, *, field_name: str = "allowed_hosts"
) -> tuple[str, ...]:
    """Validate, normalize, and deduplicate a sequence of host policy entries, preserving order."""

    if not hosts:
        return ()
    if isinstance(hosts, str):
        raise ValueError(f"{field_name} must be a list of host strings, got {hosts!r}")
    return tuple(dict.fromkeys(normalize_host_entry(entry, field_name=field_name) for entry in hosts))


def classify_host_entry(entry: str) -> HostRuleKind:
    """Classify an already-normalized host policy entry."""

    if entry.startswith("*."):
        return "wildcard_hostname"
    if "/" in entry:
        network = ip_network(entry, strict=True)
        return "ipv4_cidr" if network.version == 4 else "ipv6_cidr"
    address = _parse_ip(entry)
    if address is not None:
        return "ipv4_address" if address.version == 4 else "ipv6_address"
    return "hostname"


def load_host_file(path: str | Path, *, field_name: str = "blocked_hosts_files") -> tuple[str, ...]:
    """Read host policy entries from a text file (one entry per line; ``#`` comments and blank lines ignored)."""

    file_path = Path(os.path.expanduser(str(path)))
    lines = file_path.read_text(encoding="utf-8").splitlines()
    raw_entries: list[str] = []
    for line in lines:
        stripped = line.split("#", 1)[0].strip()
        if not stripped:
            continue
        raw_entries.append(stripped.split()[0])
    return normalize_host_entries(raw_entries, field_name=f"{field_name} ({file_path})")


def _normalize_target_host(host: str) -> str:
    target = host.strip().lower().rstrip(".")
    if target.startswith("[") and target.endswith("]"):
        target = target[1:-1]
    return target


def host_matches_rule(host: str, rule: str, *, include_subdomains: bool = False) -> bool:
    """Whether ``host`` (hostname or IP literal) matches a normalized ``rule``.

    ``include_subdomains=False`` (allowlist semantics): bare domain rules match only that exact hostname, while
    ``*.example.com`` matches subdomains at any depth and not ``example.com`` itself.
    ``include_subdomains=True`` (blocklist semantics): bare domain rules match both ``example.com`` and
    ``*.example.com``, while ``*.example.com`` matches subdomains only.
    """

    target = _normalize_target_host(host)
    if not target:
        return False
    if "/" in rule:
        target_ip = _parse_ip(target)
        if target_ip is None:
            return False
        target_ip = _unwrap_ip(target_ip)
        network = ip_network(rule, strict=True)
        return target_ip.version == network.version and target_ip in network
    rule_ip = _parse_ip(rule)
    if rule_ip is not None:
        target_ip = _parse_ip(target)
        if target_ip is None:
            return False
        return _unwrap_ip(target_ip) == _unwrap_ip(rule_ip)
    if rule.startswith("*."):
        suffix = rule[1:]  # ".example.com"
        return target.endswith(suffix) and len(target) > len(suffix)
    if target == rule:
        return True
    return include_subdomains and target.endswith(f".{rule}")


def _ip_explicitly_allowed(ip_str: str, allowed_hosts: Sequence[str]) -> bool:
    """Whether ``ip_str`` is explicitly matched by an IP literal or CIDR rule in ``allowed_hosts``."""

    for rule in allowed_hosts:
        if "/" in rule or _parse_ip(rule) is not None:
            if host_matches_rule(ip_str, rule, include_subdomains=False):
                return True
    return False


def _intersect_host_rules(left: str, right: str) -> str | None:
    """Return the narrower of two normalized allowlist rules, or None when disjoint."""

    if left == right:
        return left
    left_kind, right_kind = classify_host_entry(left), classify_host_entry(right)
    # Hostname / wildcard combinations
    if left_kind in ("hostname", "wildcard_hostname") and right_kind in ("hostname", "wildcard_hostname"):
        if left_kind == "hostname" and host_matches_rule(left, right, include_subdomains=False):
            return left
        if right_kind == "hostname" and host_matches_rule(right, left, include_subdomains=False):
            return right
        if left_kind == "wildcard_hostname" and right_kind == "wildcard_hostname":
            if left[2:].endswith(right[1:]):
                return left
            if right[2:].endswith(left[1:]):
                return right
        return None
    # IP / CIDR combinations
    left_ip = _parse_ip(left)
    right_ip = _parse_ip(right)
    left_net = _parse_network(left)
    right_net = _parse_network(right)
    if left_ip is not None and right_net is not None:
        return left if left_ip.version == right_net.version and left_ip in right_net else None
    if right_ip is not None and left_net is not None:
        return right if right_ip.version == left_net.version and right_ip in left_net else None
    if left_net is not None and right_net is not None and left_net.version == right_net.version:
        if left_net.subnet_of(right_net):
            return left
        if right_net.subnet_of(left_net):
            return right
    return None


@dataclass(frozen=True)
class NetworkPolicy:
    """Effective network egress policy for one execution phase (``[environment]``, ``[agent]``, or ``[verifier]``)."""

    mode: NetworkMode = "public"
    allowed_hosts: tuple[str, ...] = ()
    blocked_hosts: tuple[str, ...] = ()
    allow_non_global: bool = False

    def __post_init__(self) -> None:
        if self.mode not in NETWORK_MODES:
            raise ValueError(f"network_mode must be public, allowlist or no-network, got {self.mode!r}")
        normalized_allowed = normalize_host_entries(self.allowed_hosts, field_name="allowed_hosts")
        normalized_blocked = normalize_host_entries(self.blocked_hosts, field_name="blocked_hosts")
        if self.mode != "allowlist" and normalized_allowed:
            raise ValueError("allowed_hosts is only valid when network_mode='allowlist'.")
        object.__setattr__(self, "allowed_hosts", normalized_allowed)
        object.__setattr__(self, "blocked_hosts", normalized_blocked)

    @property
    def is_unrestricted(self) -> bool:
        """Full direct network access with no allowlist or blocklist filtering."""

        return self.mode == "public" and not self.blocked_hosts

    @property
    def is_offline(self) -> bool:
        """Zero egress permitted: ``no-network``, or an ``allowlist`` with no allowed hosts."""

        return self.mode == "no-network" or (self.mode == "allowlist" and not self.allowed_hosts)

    @property
    def needs_egress_proxy(self) -> bool:
        """Whether this policy requires filtered egress via the host-side proxy."""

        return not self.is_unrestricted and not self.is_offline

    def with_extra_allowed_hosts(self, extra_hosts: Sequence[str]) -> NetworkPolicy:
        """Apply Harbor trial-level ``extra_allowed_hosts``.

        Matches Harbor's ``merge_extra_allowlists``: on ``public``, leaves the policy public; on ``no-network`` or
        ``allowlist``, promotes to ``allowlist`` with the union of hosts.
        """

        normalized = normalize_host_entries(extra_hosts, field_name="extra_allowed_hosts")
        if not normalized or self.mode == "public":
            return self
        merged = tuple(dict.fromkeys([*self.allowed_hosts, *normalized]))
        return NetworkPolicy(
            mode="allowlist",
            allowed_hosts=merged,
            blocked_hosts=self.blocked_hosts,
            allow_non_global=self.allow_non_global,
        )

    def with_blocked_hosts(
        self, blocked_hosts: Sequence[str], *, allow_non_global: bool | None = None
    ) -> NetworkPolicy:
        """Add ``blocked_hosts`` to this policy (deny always overrides allow)."""

        normalized = normalize_host_entries(blocked_hosts, field_name="blocked_hosts")
        merged = tuple(dict.fromkeys([*self.blocked_hosts, *normalized]))
        return NetworkPolicy(
            mode=self.mode,
            allowed_hosts=self.allowed_hosts,
            blocked_hosts=merged,
            allow_non_global=self.allow_non_global if allow_non_global is None else allow_non_global,
        )

    def intersect(self, other: NetworkPolicy) -> NetworkPolicy:
        """Compose two policies so both hold: ``no-network`` wins, allowlists narrow, blocklists union."""

        blocked = tuple(dict.fromkeys([*self.blocked_hosts, *other.blocked_hosts]))
        allow_non_global = self.allow_non_global and other.allow_non_global
        if self.is_offline or other.is_offline:
            return NetworkPolicy(mode="no-network", blocked_hosts=blocked, allow_non_global=allow_non_global)
        if self.mode == "public" and other.mode == "public":
            return NetworkPolicy(mode="public", blocked_hosts=blocked, allow_non_global=allow_non_global)
        if self.mode == "public":
            return NetworkPolicy(
                mode="allowlist",
                allowed_hosts=other.allowed_hosts,
                blocked_hosts=blocked,
                allow_non_global=allow_non_global,
            )
        if other.mode == "public":
            return NetworkPolicy(
                mode="allowlist",
                allowed_hosts=self.allowed_hosts,
                blocked_hosts=blocked,
                allow_non_global=allow_non_global,
            )
        narrowed: list[str] = []
        for left in self.allowed_hosts:
            for right in other.allowed_hosts:
                common = _intersect_host_rules(left, right)
                if common is not None:
                    narrowed.append(common)
        return NetworkPolicy(
            mode="allowlist",
            allowed_hosts=tuple(dict.fromkeys(narrowed)),
            blocked_hosts=blocked,
            allow_non_global=allow_non_global,
        )

    def permits_host(self, host: str, *, resolved_ips: Iterable[str] = ()) -> tuple[bool, str]:
        """Return ``(allowed, reason)`` for connecting to ``host`` (with optional DNS-resolved IP strings)."""

        target = _normalize_target_host(host)
        if not target:
            return False, "invalid_host"
        if self.mode == "no-network":
            return False, "no_network"
        if self.mode == "allowlist" and not self.allowed_hosts:
            return False, "empty_allowlist"

        ips = [_normalize_target_host(ip) for ip in resolved_ips if ip]
        target_ip = _parse_ip(target)
        if target_ip is not None:
            ips = list(dict.fromkeys([_unwrap_ip(target_ip).compressed, *ips]))

        # Never proxy host loopback unless explicitly opted in (prevents sandbox -> host gateway/Ray/Slurm SSRF).
        if not self.allow_non_global and (is_loopback_host(target) or any(is_loopback_host(ip) for ip in ips)):
            explicitly_allowed = (
                self.mode == "allowlist" and ips and all(_ip_explicitly_allowed(ip, self.allowed_hosts) for ip in ips)
            )
            if not explicitly_allowed:
                return False, "loopback_blocked"

        # Blocklist always wins over allowlist or public mode.
        for rule in self.blocked_hosts:
            if host_matches_rule(target, rule, include_subdomains=True):
                return False, f"blocked_host:{rule}"
            for ip_str in ips:
                if host_matches_rule(ip_str, rule, include_subdomains=False):
                    return False, f"blocked_ip:{rule}"

        # Allowlist check.
        if self.mode == "allowlist":
            matched = any(host_matches_rule(target, rule, include_subdomains=False) for rule in self.allowed_hosts)
            if not matched and ips:
                matched = all(_ip_explicitly_allowed(ip_str, self.allowed_hosts) for ip_str in ips)
            if not matched:
                return False, "not_in_allowlist"

        # Non-global IP (RFC1918, link-local, metadata, multicast, reserved) SSRF guard.
        if not self.allow_non_global:
            for ip_str in ips:
                if is_non_global_ip(ip_str) and not (
                    self.mode == "allowlist" and _ip_explicitly_allowed(ip_str, self.allowed_hosts)
                ):
                    return False, "non_global_ip_blocked"

        return True, "allowed"

    def to_dict(self) -> dict[str, Any]:
        """Plain-dict summary suitable for outcome metadata and logs."""

        out: dict[str, Any] = {"mode": self.mode}
        if self.allowed_hosts:
            out["allowed_hosts"] = list(self.allowed_hosts)
        if self.blocked_hosts:
            out["blocked_hosts"] = list(self.blocked_hosts)
        if self.allow_non_global:
            out["allow_non_global"] = True
        return out


@dataclass(frozen=True)
class NetworkPolicyOverride:
    """Service-level network policy configuration for ``HarborEnvironmentService(network_policy=...)``.

    Backwards-compatible with the legacy string forms ``"task"`` and ``"none"``, and supports structured mappings:

    * ``mode``: ``"task"`` (follow each task's Harbor policy, default), ``"none"`` (force every phase offline),
      ``"public"`` (force public baseline, optionally constrained by ``blocked_hosts``), or ``"allowlist"``
      (intersect with or enforce ``allowed_hosts``).
    * ``allowed_hosts``: hosts for ``mode="allowlist"``.
    * ``extra_allowed_hosts``: Harbor trial-level allowlist additions applied to all phases.
    * ``agent_extra_allowed_hosts`` / ``verifier_extra_allowed_hosts``: phase-specific allowlist additions.
    * ``blocked_hosts`` / ``blocked_hosts_files``: hosts/domains/IPs/CIDRs denied across phases (bare domains block
      subdomains too; deny overrides allow).
    * ``allow_non_global``: whether the egress proxy may reach non-global IPs (default ``False``).
    """

    mode: OverrideMode = "task"
    allowed_hosts: tuple[str, ...] = ()
    extra_allowed_hosts: tuple[str, ...] = ()
    agent_extra_allowed_hosts: tuple[str, ...] = ()
    verifier_extra_allowed_hosts: tuple[str, ...] = ()
    blocked_hosts: tuple[str, ...] = ()
    blocked_hosts_files: tuple[str, ...] = ()
    allow_non_global: bool = False
    _loaded_blocked_hosts: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)

    _KNOWN_KEYS = frozenset(
        {
            "mode",
            "allowed_hosts",
            "extra_allowed_hosts",
            "agent_extra_allowed_hosts",
            "verifier_extra_allowed_hosts",
            "blocked_hosts",
            "blocked_hosts_files",
            "allow_non_global",
        }
    )

    def __post_init__(self) -> None:
        if self.mode not in OVERRIDE_MODES:
            raise ValueError(f"network_policy.mode must be one of {OVERRIDE_MODES}, got {self.mode!r}")
        if not isinstance(self.allow_non_global, bool):
            raise ValueError(f"network_policy.allow_non_global must be bool, got {self.allow_non_global!r}")
        allowed = normalize_host_entries(self.allowed_hosts, field_name="network_policy.allowed_hosts")
        if self.mode != "allowlist" and allowed:
            raise ValueError("network_policy.allowed_hosts is only valid when network_policy.mode='allowlist'.")
        extra = normalize_host_entries(self.extra_allowed_hosts, field_name="network_policy.extra_allowed_hosts")
        agent_extra = normalize_host_entries(
            self.agent_extra_allowed_hosts, field_name="network_policy.agent_extra_allowed_hosts"
        )
        verifier_extra = normalize_host_entries(
            self.verifier_extra_allowed_hosts, field_name="network_policy.verifier_extra_allowed_hosts"
        )
        blocked = normalize_host_entries(self.blocked_hosts, field_name="network_policy.blocked_hosts")
        files_raw = (
            (self.blocked_hosts_files,)
            if isinstance(self.blocked_hosts_files, str | Path)
            else tuple(self.blocked_hosts_files)
        )
        files = tuple(str(p) for p in files_raw)
        loaded: list[str] = list(blocked)
        for path in files:
            loaded.extend(load_host_file(path, field_name="network_policy.blocked_hosts_files"))
        object.__setattr__(self, "allowed_hosts", allowed)
        object.__setattr__(self, "extra_allowed_hosts", extra)
        object.__setattr__(self, "agent_extra_allowed_hosts", agent_extra)
        object.__setattr__(self, "verifier_extra_allowed_hosts", verifier_extra)
        object.__setattr__(self, "blocked_hosts", blocked)
        object.__setattr__(self, "blocked_hosts_files", files)
        object.__setattr__(self, "_loaded_blocked_hosts", tuple(dict.fromkeys(loaded)))

    @classmethod
    def coerce(cls, value: str | Mapping[str, Any] | NetworkPolicyOverride) -> NetworkPolicyOverride:
        """Accept legacy strings ``"task"`` / ``"none"``, a mapping, or a ``NetworkPolicyOverride``."""

        if isinstance(value, cls):
            return value
        if isinstance(value, str):
            if value not in ("task", "none"):
                raise ValueError(f"network_policy must be one of ('task', 'none'), got {value!r}")
            return cls(mode=value)  # type: ignore[arg-type]
        if isinstance(value, Mapping):
            unknown = sorted(set(value) - cls._KNOWN_KEYS)
            if unknown:
                raise ValueError(f"network_policy has unknown keys {unknown}")
            return cls(
                mode=value.get("mode", "task"),
                allowed_hosts=value.get("allowed_hosts") or (),
                extra_allowed_hosts=value.get("extra_allowed_hosts") or (),
                agent_extra_allowed_hosts=value.get("agent_extra_allowed_hosts") or (),
                verifier_extra_allowed_hosts=value.get("verifier_extra_allowed_hosts") or (),
                blocked_hosts=value.get("blocked_hosts") or (),
                blocked_hosts_files=value.get("blocked_hosts_files") or (),
                allow_non_global=value.get("allow_non_global", False),
            )
        raise ValueError(
            f"network_policy must be 'task', 'none', or a policy mapping, got {type(value).__name__}: {value!r}"
        )

    @property
    def forces_none(self) -> bool:
        """Whether this override forces every phase to have no network (legacy ``network_policy: none``)."""

        return (
            self.mode == "none"
            and not self.extra_allowed_hosts
            and not self.agent_extra_allowed_hosts
            and not self.verifier_extra_allowed_hosts
        )

    @property
    def all_blocked_hosts(self) -> tuple[str, ...]:
        """Combined inline ``blocked_hosts`` and entries loaded from ``blocked_hosts_files``."""

        return self._loaded_blocked_hosts

    def resolve(
        self, task_policy: NetworkPolicy, *, phase: Literal["environment", "agent", "verifier"]
    ) -> NetworkPolicy:
        """Resolve the effective ``NetworkPolicy`` for ``phase`` from ``task_policy`` and this service override."""

        if self.mode == "none":
            effective = NetworkPolicy(mode="no-network", allow_non_global=self.allow_non_global)
        elif self.mode == "public":
            effective = NetworkPolicy(mode="public", allow_non_global=self.allow_non_global)
        elif self.mode == "allowlist":
            override_policy = NetworkPolicy(
                mode="allowlist",
                allowed_hosts=self.allowed_hosts,
                allow_non_global=self.allow_non_global,
            )
            effective = task_policy.intersect(override_policy)
        else:  # "task"
            effective = NetworkPolicy(
                mode=task_policy.mode,
                allowed_hosts=task_policy.allowed_hosts,
                blocked_hosts=task_policy.blocked_hosts,
                allow_non_global=task_policy.allow_non_global or self.allow_non_global,
            )

        # Apply Harbor trial-level extra_allowed_hosts (global + phase-specific).
        phase_extra = (
            self.agent_extra_allowed_hosts
            if phase == "agent"
            else self.verifier_extra_allowed_hosts
            if phase == "verifier"
            else ()
        )
        extras = (*self.extra_allowed_hosts, *phase_extra)
        if extras:
            effective = effective.with_extra_allowed_hosts(extras)

        # Apply service-level blocklist (deny always overrides allow).
        if self._loaded_blocked_hosts:
            effective = effective.with_blocked_hosts(
                self._loaded_blocked_hosts, allow_non_global=effective.allow_non_global or self.allow_non_global
            )

        return effective


__all__ = [
    "NETWORK_MODES",
    "OVERRIDE_MODES",
    "HostRuleKind",
    "NetworkMode",
    "NetworkPolicy",
    "NetworkPolicyOverride",
    "OverrideMode",
    "classify_host_entry",
    "host_matches_rule",
    "is_loopback_host",
    "is_non_global_ip",
    "load_host_file",
    "normalize_host_entry",
    "normalize_host_entries",
]
