"""Unit tests for Harbor-aligned NetworkPolicy and NetworkPolicyOverride."""

from __future__ import annotations

from pathlib import Path

import pytest

from platoon.sandbox.network import (
    NetworkPolicy,
    NetworkPolicyOverride,
    classify_host_entry,
    host_matches_rule,
    is_loopback_host,
    is_non_global_ip,
    load_host_file,
    normalize_host_entry,
)


def test_normalize_and_classify_valid_entries() -> None:
    assert normalize_host_entry("  PyPI.Org. ") == "pypi.org"
    assert classify_host_entry("pypi.org") == "hostname"

    assert normalize_host_entry("*.PythonHosted.Org.") == "*.pythonhosted.org"
    assert classify_host_entry("*.pythonhosted.org") == "wildcard_hostname"

    assert normalize_host_entry("8.8.8.8") == "8.8.8.8"
    assert classify_host_entry("8.8.8.8") == "ipv4_address"

    assert normalize_host_entry("2001:0db8::0001") == "2001:db8::1"
    assert classify_host_entry("2001:db8::1") == "ipv6_address"

    assert normalize_host_entry("198.51.100.0/24") == "198.51.100.0/24"
    assert classify_host_entry("198.51.100.0/24") == "ipv4_cidr"

    assert normalize_host_entry("2001:db8::/32") == "2001:db8::/32"
    assert classify_host_entry("2001:db8::/32") == "ipv6_cidr"


@pytest.mark.parametrize(
    "bad",
    [
        "",
        "   ",
        "https://pypi.org",
        "http://pypi.org/simple",
        "pypi.org:443",
        "pypi.org/simple",
        "[::1]",
        "fe80::1%eth0",
        "foo.*.example.com",
        "*example.com",
        "*.1.2.3.4",
        "10.0.0.1/24",  # non-strict CIDR (host bits set)
        "*.",
        "*.*.example.com",
        "*",
        "bad host",
    ],
)
def test_normalize_rejects_invalid_harbor_entries(bad: str) -> None:
    with pytest.raises(ValueError):
        normalize_host_entry(bad)


def test_host_matches_rule_semantics() -> None:
    # Exact allowlist host does NOT match subdomains.
    assert host_matches_rule("pypi.org", "pypi.org")
    assert not host_matches_rule("files.pypi.org", "pypi.org")

    # Blocklist semantics (include_subdomains=True) matches apex and any subdomain.
    assert host_matches_rule("arxiv.org", "arxiv.org", include_subdomains=True)
    assert host_matches_rule("export.arxiv.org", "arxiv.org", include_subdomains=True)
    assert not host_matches_rule("notarxiv.org", "arxiv.org", include_subdomains=True)

    # Leading wildcard matches any subdomain depth, NOT the apex (Harbor semantics).
    assert host_matches_rule("files.pythonhosted.org", "*.pythonhosted.org")
    assert host_matches_rule("a.b.pythonhosted.org", "*.pythonhosted.org")
    assert not host_matches_rule("pythonhosted.org", "*.pythonhosted.org")

    # IP & CIDR rules.
    assert host_matches_rule("93.184.216.34", "93.184.216.34")
    assert host_matches_rule("93.184.216.34", "93.184.216.0/24")
    assert not host_matches_rule("93.184.217.1", "93.184.216.0/24")


def test_loopback_and_non_global_helpers() -> None:
    assert is_loopback_host("localhost")
    assert is_loopback_host("sub.localhost")
    assert is_loopback_host("127.0.0.1")
    assert is_loopback_host("::1")
    assert not is_loopback_host("8.8.8.8")

    assert is_non_global_ip("127.0.0.1")
    assert is_non_global_ip("10.0.0.5")
    assert is_non_global_ip("172.16.0.1")
    assert is_non_global_ip("192.168.1.1")
    assert is_non_global_ip("169.254.169.254")
    assert is_non_global_ip("::1")
    assert not is_non_global_ip("93.184.216.34")


def test_network_policy_validation_and_properties() -> None:
    pub = NetworkPolicy(mode="public")
    assert pub.is_unrestricted
    assert not pub.is_offline
    assert not pub.needs_egress_proxy

    off = NetworkPolicy(mode="no-network")
    assert not off.is_unrestricted
    assert off.is_offline
    assert not off.needs_egress_proxy

    empty_allow = NetworkPolicy(mode="allowlist", allowed_hosts=())
    assert empty_allow.is_offline
    assert not empty_allow.needs_egress_proxy

    allow = NetworkPolicy(mode="allowlist", allowed_hosts=("pypi.org", "*.pythonhosted.org"))
    assert allow.needs_egress_proxy
    assert not allow.is_offline
    assert not allow.is_unrestricted

    blocked_pub = NetworkPolicy(mode="public", blocked_hosts=("github.com",))
    assert blocked_pub.needs_egress_proxy

    with pytest.raises(ValueError, match="only valid when network_mode='allowlist'"):
        NetworkPolicy(mode="public", allowed_hosts=("pypi.org",))
    with pytest.raises(ValueError, match="only valid when network_mode='allowlist'"):
        NetworkPolicy(mode="no-network", allowed_hosts=("pypi.org",))


def test_network_policy_permits_host_and_ssrf_guard() -> None:
    policy = NetworkPolicy(
        mode="allowlist",
        allowed_hosts=("pypi.org", "*.pythonhosted.org", "93.184.216.0/24"),
        blocked_hosts=("evil.pythonhosted.org",),
    )
    assert policy.permits_host("pypi.org", resolved_ips=["151.101.0.223"]) == (True, "allowed")
    assert policy.permits_host("files.pythonhosted.org", resolved_ips=["151.101.1.63"]) == (True, "allowed")
    # Deny overrides allow.
    ok, reason = policy.permits_host("evil.pythonhosted.org", resolved_ips=["151.101.1.63"])
    assert not ok and reason.startswith("blocked_host:")
    # Wildcard does not match apex.
    ok, reason = policy.permits_host("pythonhosted.org", resolved_ips=["151.101.1.63"])
    assert not ok and reason == "not_in_allowlist"
    # DNS rebinding to private/loopback IP is blocked by default.
    ok, reason = policy.permits_host("pypi.org", resolved_ips=["127.0.0.1"])
    assert not ok and reason == "loopback_blocked"
    ok, reason = policy.permits_host("pypi.org", resolved_ips=["169.254.169.254"])
    assert not ok and reason.startswith("non_global_ip")

    # Explicit non-global IP allowlist or allow_non_global=True permits loopback for tests.
    local_policy = NetworkPolicy(mode="allowlist", allowed_hosts=("127.0.0.1",))
    assert local_policy.permits_host("127.0.0.1", resolved_ips=["127.0.0.1"]) == (True, "allowed")


def test_network_policy_extra_hosts_and_intersection() -> None:
    base_off = NetworkPolicy(mode="no-network")
    opened = base_off.with_extra_allowed_hosts(["api.openai.com"])
    assert opened.mode == "allowlist"
    assert opened.allowed_hosts == ("api.openai.com",)

    base_pub = NetworkPolicy(mode="public")
    assert base_pub.with_extra_allowed_hosts(["api.openai.com"]).mode == "public"

    a = NetworkPolicy(mode="allowlist", allowed_hosts=("*.pythonhosted.org", "pypi.org", "93.184.216.0/24"))
    b = NetworkPolicy(mode="allowlist", allowed_hosts=("files.pythonhosted.org", "93.184.216.34"))
    inter = a.intersect(b)
    assert inter.mode == "allowlist"
    assert inter.allowed_hosts == ("files.pythonhosted.org", "93.184.216.34")

    assert a.intersect(NetworkPolicy(mode="no-network")).is_offline
    assert a.intersect(NetworkPolicy(mode="public")) == a


def test_network_policy_override_coerce_and_resolve(tmp_path: Path) -> None:
    assert NetworkPolicyOverride.coerce("task").mode == "task"
    assert NetworkPolicyOverride.coerce("none").forces_none

    with pytest.raises(ValueError, match=r"network_policy must be one of \('task', 'none'\)"):
        NetworkPolicyOverride.coerce("bogus")

    hosts_file = tmp_path / "blocked.txt"
    hosts_file.write_text("# comment\ngithub.com\n*.arxiv.org  # inline comment\n", encoding="utf-8")
    assert load_host_file(hosts_file) == ("github.com", "*.arxiv.org")

    override = NetworkPolicyOverride.coerce(
        {
            "mode": "task",
            "blocked_hosts": ["huggingface.co"],
            "blocked_hosts_files": [str(hosts_file)],
            "agent_extra_allowed_hosts": ["api.anthropic.com"],
            "verifier_extra_allowed_hosts": ["pypi.org"],
        }
    )
    assert set(override.all_blocked_hosts) == {"huggingface.co", "github.com", "*.arxiv.org"}

    task_off = NetworkPolicy(mode="no-network")
    agent_eff = override.resolve(task_off, phase="agent")
    assert agent_eff.mode == "allowlist"
    assert agent_eff.allowed_hosts == ("api.anthropic.com",)
    assert "github.com" in agent_eff.blocked_hosts

    verifier_eff = override.resolve(task_off, phase="verifier")
    assert verifier_eff.allowed_hosts == ("pypi.org",)

    env_eff = override.resolve(task_off, phase="environment")
    assert env_eff.is_offline
