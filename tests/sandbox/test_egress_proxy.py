"""Async integration tests for host-side EgressProxy and EnvOverlaySandbox."""

from __future__ import annotations

import asyncio
import contextlib
import ssl
from pathlib import Path
from typing import Any

import pytest

from platoon.sandbox.base import ExecResult, SandboxSnapshot
from platoon.sandbox.egress import EgressProxy, EnvOverlaySandbox, _extract_sni
from platoon.sandbox.network import NetworkPolicy


async def _start_http_echo_server() -> tuple[asyncio.Server, int]:
    async def handle(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            first_line = head.split(b"\r\n", 1)[0].decode("ascii", errors="replace")
            body = f"ECHO:{first_line}".encode("utf-8")
            writer.write(
                b"HTTP/1.1 200 OK\r\n"
                b"Content-Type: text/plain\r\n"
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
    port = server.sockets[0].getsockname()[1]
    return server, port


def _build_client_hello(sni: str) -> bytes:
    """Build a genuine TLS ClientHello record with SNI using stdlib ssl.MemoryBIO."""

    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    in_bio = ssl.MemoryBIO()
    out_bio = ssl.MemoryBIO()
    ssl_obj = ctx.wrap_bio(in_bio, out_bio, server_hostname=sni)
    try:
        ssl_obj.do_handshake()
    except ssl.SSLWantReadError:
        pass
    return out_bio.read()


async def _raw_proxy_request(
    *,
    host: str | None = None,
    port: int | None = None,
    unix_path: Path | None = None,
    payload: bytes,
) -> bytes:
    if unix_path is not None:
        reader, writer = await asyncio.open_unix_connection(str(unix_path))
    else:
        assert host is not None and port is not None
        reader, writer = await asyncio.open_connection(host, port)
    try:
        writer.write(payload)
        await writer.drain()
        return await asyncio.wait_for(reader.read(65536), timeout=5.0)
    finally:
        writer.close()
        with contextlib.suppress(Exception):
            await writer.wait_closed()


def test_extract_tls_sni_from_real_client_hello() -> None:
    hello = _build_client_hello("secret.evil.example")
    sni, complete = _extract_sni(hello)
    assert complete and sni == "secret.evil.example"
    assert _extract_sni(b"GET / HTTP/1.1\r\n\r\n") == (None, True)


@pytest.mark.asyncio
async def test_egress_proxy_http_allow_block_and_ssrf_guard() -> None:
    server, port = await _start_http_echo_server()
    try:
        # 1. Non-global IP is blocked by default even in public mode (SSRF protection).
        ssrf_proxy = EgressProxy(NetworkPolicy(mode="public"))
        proxy_port = await ssrf_proxy.start_tcp()
        try:
            resp = await _raw_proxy_request(
                host="127.0.0.1",
                port=proxy_port,
                payload=f"GET http://127.0.0.1:{port}/secret HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode(),
            )
            assert b"403 Forbidden" in resp
            assert b"X-Platoon-Egress-Denied: loopback_blocked" in resp
            summary = ssrf_proxy.summary()
            assert summary["denied_count"] == 1
            assert summary["denied_hosts"] == ["127.0.0.1"]
        finally:
            await ssrf_proxy.stop()

        # 2. Explicit allowlist over Unix socket permits allowed target and denies unlisted target.
        proxy = EgressProxy(
            NetworkPolicy(mode="allowlist", allowed_hosts=("127.0.0.1",), allow_non_global=True),
            phase="agent",
        )
        socket_path = await proxy.start_unix()
        assert proxy.upstream_url == f"unix://{socket_path}"
        assert socket_path.exists()
        try:
            ok_resp = await _raw_proxy_request(
                unix_path=socket_path,
                payload=f"GET http://127.0.0.1:{port}/hello HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode(),
            )
            assert b"200 OK" in ok_resp
            assert b"ECHO:GET /hello HTTP/1.1" in ok_resp

            denied_resp = await _raw_proxy_request(
                unix_path=socket_path,
                payload=b"GET http://blocked.example/secret HTTP/1.1\r\nHost: blocked.example\r\n\r\n",
            )
            assert b"403 Forbidden" in denied_resp
            assert b"X-Platoon-Egress-Denied: not_in_allowlist" in denied_resp

            summary = proxy.summary()
            assert summary["allowed_count"] == 1
            assert summary["denied_count"] == 1
            assert summary["denied_events"][0]["phase"] == "agent"
            assert summary["denied_events"][0]["host"] == "blocked.example"
        finally:
            await proxy.stop()
        assert not socket_path.exists()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_egress_proxy_connect_and_sni_spoofing_rejection() -> None:
    server, port = await _start_http_echo_server()
    try:
        proxy = EgressProxy(
            NetworkPolicy(mode="allowlist", allowed_hosts=("127.0.0.1", "localhost"), allow_non_global=True),
            phase="agent",
        )
        proxy_port = await proxy.start_tcp()
        try:
            # Plain HTTP over CONNECT tunnel works when not spoofing TLS SNI.
            reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
            try:
                writer.write(f"CONNECT 127.0.0.1:{port} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode())
                await writer.drain()
                established = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
                assert b"200 Connection Established" in established

                writer.write(b"GET /tunneled HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n")
                await writer.drain()
                reply = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                assert b"ECHO:GET /tunneled HTTP/1.1" in reply
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

            # TLS ClientHello SNI spoofing: CONNECT asks for allowed "localhost", ClientHello asks for "evil.example".
            reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
            try:
                writer.write(f"CONNECT localhost:{port} HTTP/1.1\r\nHost: localhost:{port}\r\n\r\n".encode())
                await writer.drain()
                established = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=5.0)
                assert b"200 Connection Established" in established

                writer.write(_build_client_hello("evil.example"))
                await writer.drain()
                data = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                assert data == b""  # proxy closed tunnel without forwarding to upstream
            finally:
                writer.close()
                with contextlib.suppress(Exception):
                    await writer.wait_closed()

            # Wait briefly for proxy handler cleanup.
            await asyncio.sleep(0.05)
            summary = proxy.summary()
            assert summary["denied_count"] == 1
            assert summary["denied_events"][0]["reason"].startswith("sni_")
            assert summary["denied_events"][0]["sni"] == "evil.example"
        finally:
            await proxy.stop()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_egress_proxy_live_phase_switching() -> None:
    server, port = await _start_http_echo_server()
    try:
        proxy = EgressProxy(NetworkPolicy(mode="no-network"), phase="agent")
        proxy_port = await proxy.start_tcp()
        try:
            # Agent phase: offline.
            denied = await _raw_proxy_request(
                host="127.0.0.1",
                port=proxy_port,
                payload=f"GET http://127.0.0.1:{port}/a HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode(),
            )
            assert b"403 Forbidden" in denied
            assert b"X-Platoon-Egress-Denied: no_network" in denied

            # Verifier phase: open to 127.0.0.1 without restarting proxy.
            proxy.set_policy(
                NetworkPolicy(mode="allowlist", allowed_hosts=("127.0.0.1",), allow_non_global=True),
                phase="verifier",
            )
            allowed = await _raw_proxy_request(
                host="127.0.0.1",
                port=proxy_port,
                payload=f"GET http://127.0.0.1:{port}/v HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode(),
            )
            assert b"200 OK" in allowed
            assert b"ECHO:GET /v HTTP/1.1" in allowed

            # Switch back to offline.
            proxy.set_policy(NetworkPolicy(mode="no-network"), phase="agent")
            denied2 = await _raw_proxy_request(
                host="127.0.0.1",
                port=proxy_port,
                payload=f"GET http://127.0.0.1:{port}/a2 HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode(),
            )
            assert b"403 Forbidden" in denied2
            assert proxy.summary()["allowed_count"] == 1
            assert proxy.summary()["denied_count"] == 2
        finally:
            await proxy.stop()
    finally:
        server.close()
        await server.wait_closed()


class _FakeSandbox:
    def __init__(self) -> None:
        self.id = "fake-1"
        self.routes = {"egress": "http://127.0.0.1:41001"}
        self.last_env: dict[str, str] | None = None
        self.stopped = False

    async def ensure_routes(self) -> dict[str, str]:
        self.routes = {"egress": "http://127.0.0.1:42002"}
        return self.routes

    async def exec(self, cmd: Any, *, timeout_s=None, env=None, cwd=None, stdin=None) -> ExecResult:
        self.last_env = env
        return ExecResult(exit_code=0, stdout="ok", stderr="")

    async def upload(self, src, dst) -> None:
        pass

    async def download(self, src, dst):
        return None

    async def snapshot(self) -> SandboxSnapshot:
        return SandboxSnapshot(id="snap", provider="fake", data={})

    async def stop(self) -> None:
        self.stopped = True


@pytest.mark.asyncio
async def test_env_overlay_sandbox_tracks_live_route_and_stops_proxy() -> None:
    inner = _FakeSandbox()
    proxy = EgressProxy(NetworkPolicy(mode="no-network"))
    socket_path = await proxy.start_unix()
    assert socket_path.exists()

    overlay = EnvOverlaySandbox(
        inner,
        route_name="egress",
        extra_no_proxy=("db", "redis"),
        egress_proxy=proxy,
        stop_proxy=True,
    )
    assert not hasattr(overlay, "exec_as")

    await overlay.exec("echo hi", env={"NO_PROXY": "custom.local", "FOO": "bar"})
    assert inner.last_env is not None
    assert inner.last_env["HTTP_PROXY"] == "http://127.0.0.1:41001"
    assert inner.last_env["HTTPS_PROXY"] == "http://127.0.0.1:41001"
    assert inner.last_env["FOO"] == "bar"
    assert "db" in inner.last_env["NO_PROXY"]
    assert "custom.local" in inner.last_env["NO_PROXY"]

    # After ensure_routes updates the port, next exec automatically uses the new port.
    await overlay.ensure_routes()
    await overlay.exec("echo hi2")
    assert inner.last_env is not None
    assert inner.last_env["HTTP_PROXY"] == "http://127.0.0.1:42002"

    await overlay.stop()
    assert inner.stopped
    assert not socket_path.exists()


@pytest.mark.asyncio
async def test_egress_proxy_chains_through_upstream_http_proxy_and_still_blocks() -> None:
    """When an upstream HTTP proxy is configured, allowed HTTP/CONNECT requests chain through it while
    blocked hosts and spoofed TLS SNI are still rejected locally before touching the upstream proxy."""

    upstream_requests: list[bytes] = []

    async def handle_upstream(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            head = await reader.readuntil(b"\r\n\r\n")
            upstream_requests.append(head)
            first_line = head.split(b"\r\n", 1)[0].decode("iso-8859-1")
            if first_line.startswith("CONNECT "):
                writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                await writer.drain()
                data = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                writer.write(b"TUNNELED:" + data)
                await writer.drain()
            else:
                body = b"from-upstream-proxy"
                writer.write(
                    b"HTTP/1.1 200 OK\r\nContent-Length: "
                    + str(len(body)).encode()
                    + b"\r\nConnection: close\r\n\r\n"
                    + body
                )
                await writer.drain()
        finally:
            writer.close()
            await writer.wait_closed()

    upstream_server = await asyncio.start_server(handle_upstream, "127.0.0.1", 0)
    upstream_port = upstream_server.sockets[0].getsockname()[1]

    try:
        policy = NetworkPolicy(mode="public", blocked_hosts=("blocked.example",))
        proxy = EgressProxy(
            policy,
            upstream_proxy=f"http://user:secret@127.0.0.1:{upstream_port}",
        )
        proxy_port = await proxy.start_tcp()
        try:
            # 1. Blocked host is rejected locally and never hits the upstream proxy.
            denied = await _raw_proxy_request(
                host="127.0.0.1",
                port=proxy_port,
                payload=b"GET http://blocked.example/secret HTTP/1.1\r\nHost: blocked.example\r\n\r\n",
            )
            assert b"403 Forbidden" in denied
            assert len(upstream_requests) == 0

            # 2. Allowed plain HTTP chains in absolute-form with Proxy-Authorization.
            ok_http = await _raw_proxy_request(
                host="127.0.0.1",
                port=proxy_port,
                payload=b"GET http://allowed.invalid/pkg HTTP/1.1\r\nHost: allowed.invalid\r\n\r\n",
            )
            assert b"200 OK" in ok_http
            assert b"from-upstream-proxy" in ok_http
            assert len(upstream_requests) == 1
            assert upstream_requests[0].startswith(b"GET http://allowed.invalid/pkg HTTP/1.1\r\n")
            assert b"Proxy-Authorization: Basic dXNlcjpzZWNyZXQ=" in upstream_requests[0]

            # 3. Allowed CONNECT chains CONNECT through upstream proxy and relays tunnel bytes.
            reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
            try:
                writer.write(b"CONNECT allowed.invalid:443 HTTP/1.1\r\nHost: allowed.invalid:443\r\n\r\n")
                await writer.drain()
                established = await reader.readuntil(b"\r\n\r\n")
                assert b"200 Connection Established" in established
                writer.write(b"hello-over-tunnel")
                await writer.drain()
                tunnel_resp = await asyncio.wait_for(reader.read(4096), timeout=5.0)
                assert tunnel_resp == b"TUNNELED:hello-over-tunnel"
            finally:
                writer.close()
                await writer.wait_closed()
            assert len(upstream_requests) == 2
            assert upstream_requests[1].startswith(b"CONNECT allowed.invalid:443 HTTP/1.1\r\n")

            # 4. Spoofed TLS SNI on CONNECT is blocked locally before dialing upstream proxy.
            reader, writer = await asyncio.open_connection("127.0.0.1", proxy_port)
            try:
                writer.write(b"CONNECT allowed.invalid:443 HTTP/1.1\r\nHost: allowed.invalid:443\r\n\r\n")
                await writer.drain()
                established = await reader.readuntil(b"\r\n\r\n")
                assert b"200 Connection Established" in established
                writer.write(_build_client_hello("blocked.example"))
                await writer.drain()
                eof = await asyncio.wait_for(reader.read(1024), timeout=5.0)
                assert eof == b""
            finally:
                writer.close()
                await writer.wait_closed()
            assert len(upstream_requests) == 2  # Never dialed upstream for spoofed SNI!
        finally:
            await proxy.stop()
    finally:
        upstream_server.close()
        await upstream_server.wait_closed()

