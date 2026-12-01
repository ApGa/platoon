"""Integration tests for Harbor network_mode / allowed_hosts parsing, overrides, and live EgressProxy sessions."""

from __future__ import annotations

import asyncio
import contextlib
import sys
from pathlib import Path

import pytest

from platoon.envs.harbor.service import HarborEnvironmentService
from platoon.envs.harbor.task import HarborTask, HarborTaskError
from platoon.envs.service import EnvSetupError
from platoon.gateway.trace import _OutcomeFields


def _write_task(
    root: Path,
    name: str,
    *,
    toml: str,
    test_sh: str = '#!/usr/bin/env bash\necho 1 > "${PLATOON_SANDBOX_ROOT:-}/logs/verifier/reward.txt"\n',
) -> Path:
    task_dir = root / name
    (task_dir / "environment").mkdir(parents=True)
    (task_dir / "tests").mkdir(parents=True)
    (task_dir / "instruction.md").write_text("Solve the task.\n", encoding="utf-8")
    (task_dir / "task.toml").write_text(toml, encoding="utf-8")
    (task_dir / "tests" / "test.sh").write_text(test_sh, encoding="utf-8")
    return task_dir


async def _start_local_http_server() -> tuple[asyncio.Server, int]:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            line = head.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
            body = f"OK:{line}".encode("utf-8")
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                + f"Content-Length: {len(body)}\r\n".encode("ascii")
                + b"Connection: close\r\n\r\n"
                + body
            )
            await writer.drain()
        finally:
            writer.close()
            with contextlib.suppress(Exception):
                await writer.wait_closed()

    server = await asyncio.start_server(handle, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


def test_harbor_task_parses_network_policies_across_all_tables(tmp_path: Path) -> None:
    task_dir = _write_task(
        tmp_path,
        "allowlist-task",
        toml="""
[environment]
network_mode = "allowlist"
allowed_hosts = ["PyPI.org.", "*.pythonhosted.org"]

[agent]
network_mode = "allowlist"
allowed_hosts = ["api.openai.com"]

[verifier]
network_mode = "no-network"
""",
    )
    loaded = HarborTask.load(task_dir)
    assert loaded.environment_network_policy.mode == "allowlist"
    assert loaded.environment_network_policy.allowed_hosts == ("pypi.org", "*.pythonhosted.org")
    assert loaded.agent_network_policy.mode == "allowlist"
    assert loaded.agent_network_policy.allowed_hosts == ("api.openai.com",)
    assert loaded.verifier_network_policy.mode == "no-network"
    assert loaded.network == "host"
    assert loaded.verifier_network == "none"

    # Separate verifier with its own [verifier.environment] allowlist.
    sep_dir = _write_task(
        tmp_path,
        "separate-verifier-allowlist",
        toml="""
[environment]
network_mode = "no-network"

[verifier.environment]
docker_image = "python:3.12-slim"
network_mode = "allowlist"
allowed_hosts = ["pypi.org", "198.51.100.0/24"]
""",
    )
    sep = HarborTask.load(sep_dir)
    assert sep.agent_network_policy.is_offline
    assert sep.verifier_environment is not None
    assert sep.verifier_environment.network_policy is not None
    assert sep.verifier_environment.network_policy.mode == "allowlist"
    assert sep.verifier_environment.network_policy.allowed_hosts == ("pypi.org", "198.51.100.0/24")

    # Legacy allow_internet = false applies when neither network_mode nor allowed_hosts is set.
    legacy_dir = _write_task(
        tmp_path,
        "legacy-offline",
        toml="""
[environment]
allow_internet = false
""",
    )
    legacy = HarborTask.load(legacy_dir)
    assert legacy.environment_network_policy.is_offline
    assert legacy.agent_network_policy.is_offline
    assert legacy.verifier_network_policy.is_offline


@pytest.mark.parametrize(
    "bad_toml",
    [
        '[environment]\nnetwork_mode = "public"\nallowed_hosts = ["pypi.org"]\n',
        '[environment]\nnetwork_mode = "allowlist"\nallowed_hosts = ["https://pypi.org"]\n',
        '[environment]\nnetwork_mode = "allowlist"\nallowed_hosts = ["pypi.org:443"]\n',
        '[environment]\nnetwork_mode = "allowlist"\nallowed_hosts = ["10.0.0.1/24"]\n',
        '[agent]\nallowed_hosts = ["pypi.org"]\n',
        '[verifier.environment]\ndocker_image = "alpine"\nnetwork_mode = "no-network"\nallowed_hosts = ["pypi.org"]\n',
    ],
)
def test_harbor_task_rejects_invalid_allowed_hosts(tmp_path: Path, bad_toml: str) -> None:
    task_dir = _write_task(tmp_path, "bad-policy", toml=bad_toml)
    with pytest.raises(HarborTaskError):
        HarborTask.load(task_dir)


@pytest.mark.asyncio
async def test_harbor_service_refuses_allowlist_when_provider_forbids_network_none(tmp_path: Path) -> None:
    _write_task(
        tmp_path,
        "allowlist-task",
        toml="""
[environment]
network_mode = "allowlist"
allowed_hosts = ["pypi.org"]
""",
    )
    service = HarborEnvironmentService(
        dataset_dir=tmp_path,
        provider="singularity",
        default_image="docker://python:3.12-slim",
    )
    with pytest.raises(EnvSetupError, match="without a network"):
        await service.check_tasks("train", ["allowlist-task"])


@pytest.mark.asyncio
async def test_live_process_provider_egress_proxy_and_phase_switching(tmp_path: Path) -> None:
    server, port = await _start_local_http_server()
    py = sys.executable
    # Verifier tests that:
    # 1. During verifier phase, HTTP_PROXY reaches allowed 127.0.0.1:<port>
    # 2. Disallowed host "blocked.example" returns HTTP 403 from EgressProxy
    test_sh = f"""#!/usr/bin/env bash
set -euo pipefail
{py} - <<'PY'
import os, urllib.request, urllib.error

proxy_url = os.environ.get("HTTP_PROXY")
assert proxy_url, "HTTP_PROXY missing in verifier"
os.environ.pop("NO_PROXY", None)
os.environ.pop("no_proxy", None)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({{"http": proxy_url}}))
with opener.open("http://127.0.0.1:{port}/verifier-ok", timeout=5) as resp:
    body = resp.read().decode()
    assert resp.status == 200 and "OK:GET /verifier-ok" in body, body

try:
    opener.open("http://blocked.example/secret", timeout=5)
    raise AssertionError("blocked.example should have been denied")
except urllib.error.HTTPError as exc:
    assert exc.code == 403, exc.code
PY
echo 1 > "${{PLATOON_SANDBOX_ROOT:-}}/logs/verifier/reward.txt"
"""
    _write_task(
        tmp_path,
        "phase-switch",
        toml="""
[environment]
network_mode = "no-network"

[agent]
network_mode = "no-network"

[verifier]
network_mode = "allowlist"
allowed_hosts = ["127.0.0.1"]
""",
        test_sh=test_sh,
    )
    service = HarborEnvironmentService(
        dataset_dir=tmp_path,
        provider="process",
        default_image="process",
        network_policy={"mode": "task", "allow_non_global": True},
    )
    try:
        task = await service.get_task("phase-switch")
        session = await service.open(task, rollout_id="rollout-1")
        try:
            proxy = session._lease.egress_proxy
            assert proxy is not None
            socket_path = proxy.socket_path
            assert socket_path is not None and socket_path.exists()

            # Agent phase is no-network: request explicitly sent through HTTP_PROXY is denied with 403!
            res = await session.sandbox.exec(
                [
                    py,
                    "-c",
                    f"import os, urllib.request, urllib.error\n"
                    f"os.environ.pop('NO_PROXY', None); os.environ.pop('no_proxy', None)\n"
                    f"handler = urllib.request.ProxyHandler({{'http': os.environ['HTTP_PROXY']}})\n"
                    f"opener = urllib.request.build_opener(handler)\n"
                    f"try:\n"
                    f"    opener.open('http://127.0.0.1:{port}/agent-try', timeout=5)\n"
                    f"    print('UNEXPECTED_OK')\n"
                    f"except urllib.error.HTTPError as e:\n"
                    f"    print('DENIED', e.code, e.headers.get('X-Platoon-Egress-Denied'))\n",
                ]
            )
            assert res.exit_code == 0, res.stderr
            assert "DENIED 403 no_network" in res.stdout

            # Grading switches the SAME proxy live to verifier's allowlist!
            outcome = await session.grade()
            assert outcome.status == "scored", outcome
            assert outcome.reward == 1.0, outcome.metadata
            egress = outcome.metadata["egress"]
            assert egress["allowed_count"] == 1
            assert egress["denied_count"] == 2
            phases = [e["phase"] for e in egress["denied_events"]]
            assert phases == ["agent", "verifier"]

            # Trace propagation carries egress summary onto trajectory outcome.
            fields = _OutcomeFields.of(outcome)
            assert fields.summary is not None
            assert fields.summary["egress"]["denied_count"] == 2
        finally:
            await session.close()
        assert not socket_path.exists()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_live_process_provider_separate_verifier_allowlist(tmp_path: Path) -> None:
    server, port = await _start_local_http_server()
    py = sys.executable
    test_sh = f"""#!/usr/bin/env bash
set -euo pipefail
{py} - <<'PY'
import os, urllib.request, urllib.error

proxy_url = os.environ.get("HTTP_PROXY")
assert proxy_url, "HTTP_PROXY missing in separate verifier"
os.environ.pop("NO_PROXY", None)
os.environ.pop("no_proxy", None)
opener = urllib.request.build_opener(urllib.request.ProxyHandler({{"http": proxy_url}}))
with opener.open("http://127.0.0.1:{port}/sep-ok", timeout=5) as resp:
    assert resp.status == 200
try:
    opener.open("http://forbidden.example/x", timeout=5)
    raise AssertionError("forbidden.example should be blocked")
except urllib.error.HTTPError as exc:
    assert exc.code == 403
PY
echo 1 > "${{PLATOON_SANDBOX_ROOT:-}}/logs/verifier/reward.txt"
"""
    _write_task(
        tmp_path,
        "sep-verifier",
        toml="""
[environment]
network_mode = "no-network"

[verifier.environment]
network_mode = "allowlist"
allowed_hosts = ["127.0.0.1"]
""",
        test_sh=test_sh,
    )
    service = HarborEnvironmentService(
        dataset_dir=tmp_path,
        provider="process",
        default_image="process",
        network_policy={"mode": "task", "allow_non_global": True},
    )
    try:
        task = await service.get_task("sep-verifier")
        session = await service.open(task, rollout_id="rollout-sep")
        try:
            # Agents sandbox is offline (no proxy needed there); separate verifier runs its own proxy.
            assert session._lease.egress_proxy is None
            outcome = await session.grade()
            assert outcome.status == "scored" and outcome.reward == 1.0, outcome
            assert outcome.metadata["verifier_egress"]["allowed_count"] == 1
            assert outcome.metadata["verifier_egress"]["denied_hosts"] == ["forbidden.example"]
            assert outcome.metadata["egress"] == outcome.metadata["verifier_egress"]
        finally:
            await session.close()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_live_process_provider_service_blocklist_override(tmp_path: Path) -> None:
    server, port = await _start_local_http_server()
    py = sys.executable
    blocked_file = tmp_path / "blocked.txt"
    blocked_file.write_text("arxiv.org\ngithub.com\n", encoding="utf-8")
    _write_task(
        tmp_path,
        "open-task",
        toml="""
[environment]
network_mode = "public"
""",
    )
    service = HarborEnvironmentService(
        dataset_dir=tmp_path,
        provider="process",
        default_image="process",
        network_policy={
            "mode": "task",
            "blocked_hosts_files": [str(blocked_file)],
            "allow_non_global": True,
        },
    )
    try:
        task = await service.get_task("open-task")
        session = await service.open(task, rollout_id="rollout-2")
        try:
            # Non-blocked host reaches local test server.
            ok = await session.sandbox.exec(
                [
                    py,
                    "-c",
                    f"import urllib.request; "
                    f"print(urllib.request.urlopen('http://127.0.0.1:{port}/ok', timeout=5).read().decode())",
                ]
            )
            assert ok.exit_code == 0 and "OK:GET /ok" in ok.stdout

            # Blocked subdomain is denied by EgressProxy.
            blocked = await session.sandbox.exec(
                [
                    py,
                    "-c",
                    "import urllib.request, urllib.error\n"
                    "try:\n"
                    "    urllib.request.urlopen('http://export.arxiv.org/abs/1234', timeout=5)\n"
                    "except urllib.error.HTTPError as e:\n"
                    "    print('BLOCKED', e.code, e.headers.get('X-Platoon-Egress-Denied'))\n",
                ]
            )
            assert blocked.exit_code == 0
            assert "BLOCKED 403 blocked_host:arxiv.org" in blocked.stdout

            outcome = await session.grade()
            assert outcome.reward == 1.0
            assert outcome.metadata["egress"]["denied_hosts"] == ["export.arxiv.org"]
        finally:
            await session.close()
    finally:
        server.close()
        await server.wait_closed()
