"""Portable, rootless host-side HTTP(S) egress proxy for network-isolated sandboxes.

Instead of requiring ``CAP_NET_ADMIN`` / ``nftables`` sidecars (which cannot run in rootless HPC Apptainer /
Singularity / Enroot sandboxes), platoon runs filtered-network sandboxes with ``network="none"`` and exposes a
host-side :class:`EgressProxy` over a private Unix socket via platoon's existing route forwarder
(:mod:`platoon.sandbox.routes`, upstream name :data:`~platoon.sandbox.routes.EGRESS`).  Inside the sandbox, every
command receives ``HTTP_PROXY`` / ``HTTPS_PROXY`` / ``ALL_PROXY`` (and lowercase twins) pointing at the loopback
forwarder, with ``NO_PROXY`` preserving direct access to loopback (the model gateway route) and stack sidecars.

Security properties (informed by PrimeIntellect's ``verifiers`` egress proxy and Harbor's network policy spec):

* **Zero direct-egress bypass**: the sandbox's network namespace has no external interface (``network="none"``), so
  raw TCP, raw UDP, DNS tunneling, and direct IP literals outside the proxy are blocked by the kernel.
* **Host-side DNS resolution + SSRF guard**: DNS resolves on the host, and every resolved IP is validated against
  ``blocked_hosts``, ``allowed_hosts``, and non-global IP checks (blocking loopback, RFC1918, link-local, metadata
  endpoints such as ``169.254.169.254``, and training infrastructure on the host).
* **TLS ClientHello SNI verification**: on ``CONNECT`` tunnels whose payload starts with a TLS handshake record,
  the proxy inspects the ClientHello SNI via Python's stdlib ``ssl.MemoryBIO`` before forwarding upstream, preventing
  ``CONNECT allowed.com:443`` + spoofed SNI domain-fronting attacks.
* **Zero-restart dynamic phase switching**: :meth:`EgressProxy.set_policy` atomically switches the active
  :class:`~platoon.sandbox.network.NetworkPolicy` between ``[environment]``, ``[agent]``, and ``[verifier]`` phases
  (cancelling active tunnels when tightening), enabling Harbor phase transitions on single-container sandboxes across
  every provider (Docker, Podman, Apptainer, Singularity, Enroot, Process, gVisor).
* **Structured audit log**: every allowed and denied request is recorded as an :class:`EgressEvent` so outcomes and
  :mod:`platoon.guards.web_guard` can inspect real network denials.
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
import os
import shutil
import socket
import ssl
import time
import urllib.request
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

from platoon.sandbox.base import DownloadReport, ExecResult, Sandbox, SandboxSnapshot
from platoon.sandbox.network import NetworkPolicy
from platoon.utils import scratch

logger = logging.getLogger(__name__)

_HEADER_TIMEOUT_S = 15.0
_CONNECT_TIMEOUT_S = 30.0
_IO_TIMEOUT_S = 300.0
_MAX_HEADER_BYTES = 65536
_MAX_CLIENT_HELLO_BYTES = 1 << 18  # 256 KiB
_MAX_RECORDED_EVENTS = 1000
_MAX_DENIED_SUMMARY_EVENTS = 50
_DEFAULT_NO_PROXY = ("127.0.0.1", "localhost", "::1")

_HOP_BY_HOP_HEADERS = frozenset(
    {
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "trailers",
        "transfer-encoding",
        "upgrade",
    }
)


@dataclass(frozen=True)
class EgressEvent:
    """One connection attempt evaluated by :class:`EgressProxy`."""

    timestamp: float
    phase: str
    method: str
    host: str
    port: int
    allowed: bool
    reason: str
    sni: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "timestamp": round(self.timestamp, 3),
            "phase": self.phase,
            "method": self.method,
            "host": self.host,
            "port": self.port,
            "allowed": self.allowed,
            "reason": self.reason,
        }
        if self.sni is not None:
            out["sni"] = self.sni
        return out


def proxy_env(proxy_url: str, *, extra_no_proxy: Sequence[str] = ()) -> dict[str, str]:
    """Environment variables directing HTTP(S) clients in a sandbox through ``proxy_url``."""

    no_proxy = ",".join(dict.fromkeys([*_DEFAULT_NO_PROXY, *(h for h in extra_no_proxy if h)]))
    return {
        "HTTP_PROXY": proxy_url,
        "HTTPS_PROXY": proxy_url,
        "ALL_PROXY": proxy_url,
        "http_proxy": proxy_url,
        "https_proxy": proxy_url,
        "all_proxy": proxy_url,
        "NO_PROXY": no_proxy,
        "no_proxy": no_proxy,
    }


def merge_proxy_env(base_env: Mapping[str, str], call_env: Mapping[str, str] | None) -> dict[str, str]:
    """Layer ``call_env`` over ``base_env`` while preserving loopback entries in ``NO_PROXY`` / ``no_proxy``."""

    merged = dict(base_env)
    if not call_env:
        return merged
    merged.update(call_env)
    for key in ("NO_PROXY", "no_proxy"):
        if key in base_env and key in call_env:
            base_items = [item.strip() for item in base_env[key].split(",") if item.strip()]
            call_items = [item.strip() for item in call_env[key].split(",") if item.strip()]
            merged[key] = ",".join(dict.fromkeys([*call_items, *base_items]))
    return merged


def _extract_sni(data: bytes) -> tuple[str | None, bool]:
    """Inspect buffered TLS ClientHello bytes via stdlib ``ssl.MemoryBIO``.

    Returns ``(sni, complete)`` where ``complete`` is False when more handshake record bytes are needed.
    """

    server_name: str | None = None

    def on_servername(_ssl_obj: ssl.SSLObject, name: str | None, _ctx: ssl.SSLContext) -> None:
        nonlocal server_name
        server_name = name

    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.set_servername_callback(on_servername)
    incoming = ssl.MemoryBIO()
    tls = context.wrap_bio(incoming, ssl.MemoryBIO(), server_side=True)
    incoming.write(data)
    try:
        tls.do_handshake()
    except ssl.SSLWantReadError:
        return (server_name.lower().rstrip(".") if server_name else None, server_name is not None)
    except ssl.SSLError:
        # OpenSSL aborts the handshake after invoking the SNI callback because no cert is loaded;
        # ``server_name`` has already been captured if the ClientHello carried an SNI extension.
        return (server_name.lower().rstrip(".") if server_name else None, True)
    return (server_name.lower().rstrip(".") if server_name else None, True)


async def _peek_client_hello(reader: asyncio.StreamReader) -> tuple[bytes, str | None]:
    """Read initial bytes of a ``CONNECT`` tunnel; if TLS ClientHello, extract SNI and return buffered bytes."""

    try:
        first = await asyncio.wait_for(reader.readexactly(1), timeout=2.0)
    except (TimeoutError, asyncio.IncompleteReadError):
        return b"", None
    if first[0] != 22:  # Not a TLS handshake record (0x16); pass through raw bytes untouched.
        return first, None
    try:
        rest_header = await asyncio.wait_for(reader.readexactly(4), timeout=_HEADER_TIMEOUT_S)
    except (TimeoutError, asyncio.IncompleteReadError):
        return first, None
    header = first + rest_header
    length = int.from_bytes(header[3:5], "big")
    if length > (1 << 14) + 2048:
        return header, None
    records = bytearray(header)
    try:
        payload = await asyncio.wait_for(reader.readexactly(length), timeout=_HEADER_TIMEOUT_S)
    except (TimeoutError, asyncio.IncompleteReadError):
        return bytes(records), None
    records.extend(payload)
    while len(records) <= _MAX_CLIENT_HELLO_BYTES:
        sni, complete = _extract_sni(bytes(records))
        if complete:
            return bytes(records), sni
        try:
            next_header = await asyncio.wait_for(reader.readexactly(5), timeout=_HEADER_TIMEOUT_S)
        except (TimeoutError, asyncio.IncompleteReadError):
            break
        if next_header[0] != 22:
            records.extend(next_header)
            break
        next_len = int.from_bytes(next_header[3:5], "big")
        if next_len > (1 << 14) + 2048 or len(records) + 5 + next_len > _MAX_CLIENT_HELLO_BYTES:
            records.extend(next_header)
            break
        try:
            next_payload = await asyncio.wait_for(reader.readexactly(next_len), timeout=_HEADER_TIMEOUT_S)
        except (TimeoutError, asyncio.IncompleteReadError):
            records.extend(next_header)
            break
        records.extend(next_header)
        records.extend(next_payload)
    return bytes(records), None


def _parse_connect_authority(target: str) -> tuple[str, int] | None:
    """Parse ``host:port`` or ``[ipv6]:port`` authority from an HTTP ``CONNECT`` request target."""

    if not target or "/" in target or "://" in target:
        return None
    try:
        parsed = urlsplit(f"//{target}")
        host = parsed.hostname
        port = parsed.port
    except ValueError:
        return None
    if not host:
        return None
    return host.lower().rstrip("."), port if port is not None else 443


def _parse_http_target(target: str, host_header: str | None) -> tuple[str, str, int, str] | None:
    """Parse absolute-form HTTP proxy target into ``(scheme, host, port, origin_path)``."""

    parsed = urlsplit(target)
    if parsed.scheme:
        scheme = parsed.scheme.lower()
        if scheme not in ("http", "https"):
            return None
        try:
            host = parsed.hostname
            port = parsed.port
        except ValueError:
            return None
        if not host:
            return None
        default_port = 443 if scheme == "https" else 80
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        return scheme, host.lower().rstrip("."), port if port is not None else default_port, path
    if host_header:
        authority = _parse_connect_authority(host_header.strip())
        if authority is not None:
            host, _ = authority
            try:
                port = urlsplit(f"//{host_header.strip()}").port or 80
            except ValueError:
                return None
            return "http", host, port, target or "/"
    return None


async def _relay(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    upstream_reader: asyncio.StreamReader,
    upstream_writer: asyncio.StreamWriter,
) -> None:
    async def pipe(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while True:
                chunk = await asyncio.wait_for(reader.read(65536), timeout=_IO_TIMEOUT_S)
                if not chunk:
                    break
                writer.write(chunk)
                await asyncio.wait_for(writer.drain(), timeout=_IO_TIMEOUT_S)
        except (TimeoutError, ConnectionError, OSError, asyncio.CancelledError):
            pass
        finally:
            with contextlib.suppress(Exception):
                if writer.can_write_eof():
                    writer.write_eof()

    tasks = [
        asyncio.create_task(pipe(client_reader, upstream_writer)),
        asyncio.create_task(pipe(upstream_reader, client_writer)),
    ]
    try:
        await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


@dataclass(frozen=True)
class _UpstreamProxy:
    """Parsed HTTP upstream proxy endpoint for chaining out of proxy-only enclaves (e.g. HPC compute nodes)."""

    host: str
    port: int
    auth_header: str | None = None


def _matches_no_proxy(host: str, no_proxy: str) -> bool:
    """Return True when ``host`` is covered by a comma-separated ``NO_PROXY`` string."""

    normalized = host.lower().strip("[]").rstrip(".")
    for raw in no_proxy.split(","):
        entry = raw.strip().lower()
        if not entry:
            continue
        if entry == "*":
            return True
        if entry.startswith("[") and "]" in entry:
            entry = entry[1 : entry.index("]")]
        elif entry.count(":") == 1:
            entry = entry.partition(":")[0]
        entry = entry.lstrip(".").rstrip(".")
        if entry and (normalized == entry or normalized.endswith(f".{entry}")):
            return True
    return False


def _parse_upstream_proxy(raw: str) -> _UpstreamProxy | None:
    """Parse an HTTP proxy URL into host, port, and optional Basic Proxy-Authorization value."""

    if not raw or not raw.strip():
        return None
    parts = urlsplit(raw.strip() if "://" in raw else f"http://{raw.strip()}")
    if parts.scheme.lower() != "http":
        logger.debug("Ignoring non-http upstream proxy scheme %r in EgressProxy", parts.scheme)
        return None
    host = parts.hostname
    if not host:
        return None
    port = parts.port or 80
    auth_header: str | None = None
    if parts.username is not None:
        creds = f"{unquote(parts.username)}:{unquote(parts.password or '')}".encode()
        auth_header = "Basic " + base64.b64encode(creds).decode("ascii")
    return _UpstreamProxy(host=host, port=port, auth_header=auth_header)


def _format_authority(host: str, port: int) -> str:
    return f"[{host}]:{port}" if ":" in host else f"{host}:{port}"


class EgressProxy:
    """Async host-side HTTP/HTTPS proxy enforcing a live-updatable :class:`NetworkPolicy`."""

    def __init__(
        self,
        policy: NetworkPolicy,
        *,
        phase: str = "agent",
        socket_dir: Path | None = None,
        upstream_proxy: str | None = None,
        use_env_proxy: bool = True,
    ) -> None:
        self._policy = policy
        self._phase = phase
        self._socket_dir = socket_dir
        self._explicit_upstream_proxy = _parse_upstream_proxy(upstream_proxy) if upstream_proxy else None
        self._use_env_proxy = use_env_proxy
        self._owned_dir: Path | None = None
        self._socket_path: Path | None = None
        self._server: asyncio.Server | None = None
        self._port: int | None = None
        self._handlers: set[asyncio.Task[Any]] = set()
        self._events: list[EgressEvent] = []
        self._allowed_count = 0
        self._denied_count = 0
        self._denied_hosts: dict[str, int] = {}

    def _select_upstream_proxy(self, scheme: str, host: str) -> _UpstreamProxy | None:
        """Select an upstream HTTP proxy for ``(scheme, host)``, if explicitly configured or set in host env."""

        if self._explicit_upstream_proxy is not None:
            return self._explicit_upstream_proxy
        if not self._use_env_proxy:
            return None
        normalized = host.lower().strip("[]").rstrip(".")
        if normalized in ("127.0.0.1", "localhost", "::1"):
            return None
        proxies = urllib.request.getproxies_environment()
        no_proxy = proxies.get("no", "")
        if no_proxy and _matches_no_proxy(normalized, no_proxy):
            return None
        candidate = proxies.get(scheme) or proxies.get("all")
        if not candidate:
            return None
        return _parse_upstream_proxy(candidate)

    @property
    def policy(self) -> NetworkPolicy:
        return self._policy

    @property
    def phase(self) -> str:
        return self._phase

    @property
    def socket_path(self) -> Path | None:
        """Host path of the Unix socket when started with :meth:`start_unix`."""

        return self._socket_path

    @property
    def upstream_url(self) -> str:
        """``unix://...`` URL suitable for ``SandboxSpec.upstreams["egress"]``."""

        if self._socket_path is None:
            raise RuntimeError("EgressProxy has not been started on a Unix socket")
        return f"unix://{self._socket_path}"

    @property
    def port(self) -> int | None:
        """TCP port when started with :meth:`start_tcp` (primarily for tests)."""

        return self._port

    @property
    def events(self) -> list[EgressEvent]:
        return list(self._events)

    @property
    def denied_events(self) -> list[EgressEvent]:
        return [event for event in self._events if not event.allowed]

    def set_policy(
        self,
        policy: NetworkPolicy,
        *,
        phase: str | None = None,
        close_active: bool = False,
    ) -> None:
        """Atomically replace the active policy (e.g. switching from ``[agent]`` to ``[verifier]``).

        When ``close_active=True`` (or when switching to an offline policy), active tunnel handlers are cancelled so
        connections opened during an earlier phase cannot remain open into a stricter phase.
        """

        self._policy = policy
        if phase is not None:
            self._phase = phase
        if close_active or policy.is_offline:
            for handler in list(self._handlers):
                handler.cancel()

    def summary(self, *, phase: str | None = None) -> dict[str, Any]:
        """Structured summary for ``outcome.metadata["egress"]`` and :mod:`platoon.guards.web_guard`."""

        if phase is None:
            denied = [event for event in self._events if not event.allowed]
            allowed_count = self._allowed_count
            denied_count = self._denied_count
            denied_hosts = dict(self._denied_hosts)
        else:
            phase_events = [event for event in self._events if event.phase == phase]
            denied = [event for event in phase_events if not event.allowed]
            allowed_count = sum(1 for event in phase_events if event.allowed)
            denied_count = len(denied)
            denied_hosts = {}
            for event in denied:
                denied_hosts[event.host] = denied_hosts.get(event.host, 0) + 1
        return {
            "allowed_count": allowed_count,
            "denied_count": denied_count,
            "denied_hosts": sorted(denied_hosts),
            "denied_events": [event.to_dict() for event in denied[:_MAX_DENIED_SUMMARY_EVENTS]],
        }

    async def start_unix(self) -> Path:
        """Start listening on a private host Unix socket (bound read-only into the sandbox by ``SandboxRoutes``)."""

        if self._server is not None:
            assert self._socket_path is not None
            return self._socket_path
        if self._socket_dir is None:
            directory = Path(scratch.mkdtemp("platoon-egress-"))
            self._owned_dir = directory
        else:
            directory = self._socket_dir
            directory.mkdir(parents=True, exist_ok=True)
        socket_path = directory / "egress.sock"
        if socket_path.exists():
            socket_path.unlink()
        self._server = await asyncio.start_unix_server(self._handle_client, path=str(socket_path))
        os.chmod(socket_path, 0o666)
        self._socket_path = socket_path
        return socket_path

    async def start_tcp(self, host: str = "127.0.0.1", port: int = 0) -> int:
        """Start listening on a loopback TCP socket (primarily for unit tests)."""

        if self._server is not None:
            assert self._port is not None
            return self._port
        self._server = await asyncio.start_server(self._handle_client, host=host, port=port)
        self._port = self._server.sockets[0].getsockname()[1]
        return self._port

    async def stop(self) -> None:
        """Close the listener, cancel in-flight relays, and remove any owned Unix-socket directory."""

        server, self._server = self._server, None
        if server is not None:
            server.close()
            handlers = list(self._handlers)
            for handler in handlers:
                handler.cancel()
            await asyncio.gather(*handlers, return_exceptions=True)
            with contextlib.suppress(Exception):
                await server.wait_closed()
        if self._socket_path is not None:
            with contextlib.suppress(OSError):
                self._socket_path.unlink()
            self._socket_path = None
        if self._owned_dir is not None:
            shutil.rmtree(self._owned_dir, ignore_errors=True)
            self._owned_dir = None

    def _record(
        self,
        *,
        phase: str,
        method: str,
        host: str,
        port: int,
        allowed: bool,
        reason: str,
        sni: str | None = None,
    ) -> None:
        if allowed:
            self._allowed_count += 1
        else:
            self._denied_count += 1
            if host:
                self._denied_hosts[host] = self._denied_hosts.get(host, 0) + 1
        if len(self._events) < _MAX_RECORDED_EVENTS:
            self._events.append(
                EgressEvent(
                    timestamp=time.time(),
                    phase=phase,
                    method=method,
                    host=host,
                    port=port,
                    allowed=allowed,
                    reason=reason,
                    sni=sni,
                )
            )

    async def _send_error(
        self,
        writer: asyncio.StreamWriter,
        status: int,
        phrase: str,
        message: str,
        *,
        denied_reason: str | None = None,
    ) -> None:
        body = (message + "\n").encode("utf-8", errors="replace")
        headers = [
            f"HTTP/1.1 {status} {phrase}",
            "Content-Type: text/plain; charset=utf-8",
            f"Content-Length: {len(body)}",
            "Connection: close",
        ]
        if denied_reason:
            headers.append(f"X-Platoon-Egress-Denied: {denied_reason}")
        payload = ("\r\n".join(headers) + "\r\n\r\n").encode("ascii") + body
        writer.write(payload)
        with contextlib.suppress(Exception):
            await asyncio.wait_for(writer.drain(), timeout=_HEADER_TIMEOUT_S)

    async def _resolve_and_check(
        self,
        policy: NetworkPolicy,
        host: str,
        port: int,
        *,
        allow_unresolved: bool = False,
    ) -> tuple[bool, str, list[tuple[int, int, int, str, Any]]]:
        """Check ``policy`` before and after host-side DNS resolution; return ``(allowed, reason, addrinfos)``."""

        allowed, reason = policy.permits_host(host)
        if not allowed:
            return False, reason, []
        loop = asyncio.get_running_loop()
        try:
            addrinfos = await asyncio.wait_for(
                loop.getaddrinfo(host, port, type=socket.SOCK_STREAM),
                timeout=_CONNECT_TIMEOUT_S,
            )
        except (OSError, TimeoutError) as exc:
            if allow_unresolved:
                return True, "allowed", []
            return False, f"dns_error:{type(exc).__name__}", []
        if not addrinfos:
            if allow_unresolved:
                return True, "allowed", []
            return False, "dns_empty", []
        resolved_ips = list(dict.fromkeys(str(info[4][0]) for info in addrinfos))
        allowed, reason = policy.permits_host(host, resolved_ips=resolved_ips)
        if not allowed:
            return False, reason, []
        return True, reason, addrinfos

    async def _dial(
        self, addrinfos: Sequence[tuple[int, int, int, str, Any]]
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Connect directly to one of the already-validated resolved socket addresses (prevents DNS rebinding)."""

        last_error: Exception | None = None
        for family, socktype, proto, _canon, sockaddr in addrinfos:
            sock = socket.socket(family, socktype, proto)
            sock.setblocking(False)
            try:
                loop = asyncio.get_running_loop()
                await asyncio.wait_for(loop.sock_connect(sock, sockaddr), timeout=_CONNECT_TIMEOUT_S)
                return await asyncio.open_connection(sock=sock)
            except Exception as exc:
                last_error = exc
                sock.close()
        assert last_error is not None
        raise last_error

    async def _dial_upstream_proxy(
        self, upstream: _UpstreamProxy
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Open a TCP connection to a configured upstream HTTP proxy."""

        return await asyncio.wait_for(
            asyncio.open_connection(upstream.host, upstream.port),
            timeout=_CONNECT_TIMEOUT_S,
        )

    async def _dial_connect_via_upstream(
        self, upstream: _UpstreamProxy, host: str, port: int
    ) -> tuple[asyncio.StreamReader, asyncio.StreamWriter]:
        """Open a ``CONNECT`` tunnel to ``host:port`` through an upstream HTTP proxy."""

        authority = _format_authority(host, port)
        upstream_reader, upstream_writer = await self._dial_upstream_proxy(upstream)
        try:
            req_lines = [f"CONNECT {authority} HTTP/1.1", f"Host: {authority}"]
            if upstream.auth_header:
                req_lines.append(f"Proxy-Authorization: {upstream.auth_header}")
            req_lines.append("Proxy-Connection: keep-alive")
            upstream_writer.write(("\r\n".join(req_lines) + "\r\n\r\n").encode("iso-8859-1"))
            await asyncio.wait_for(upstream_writer.drain(), timeout=_HEADER_TIMEOUT_S)
            resp_head = await asyncio.wait_for(upstream_reader.readuntil(b"\r\n\r\n"), timeout=_HEADER_TIMEOUT_S)
            status_line = resp_head.split(b"\r\n", 1)[0].decode("iso-8859-1", errors="replace")
            status_parts = status_line.split(" ", 2)
            if len(status_parts) < 2 or not status_parts[1].startswith("2"):
                raise ConnectionError(f"upstream proxy CONNECT rejected: {status_line}")
            return upstream_reader, upstream_writer
        except Exception:
            with contextlib.suppress(Exception):
                upstream_writer.close()
                await upstream_writer.wait_closed()
            raise

    async def _handle_client(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        if task is not None:
            self._handlers.add(task)
        upstream_writer: asyncio.StreamWriter | None = None
        try:
            try:
                raw_head = await asyncio.wait_for(reader.readuntil(b"\r\n\r\n"), timeout=_HEADER_TIMEOUT_S)
            except (TimeoutError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
                return
            if len(raw_head) > _MAX_HEADER_BYTES:
                await self._send_error(writer, 431, "Request Header Fields Too Large", "Request headers too large")
                return

            lines = raw_head[:-4].decode("iso-8859-1").split("\r\n")
            if not lines:
                return
            parts = lines[0].split(" ", 2)
            if len(parts) != 3:
                await self._send_error(writer, 400, "Bad Request", "Malformed HTTP request line")
                return
            method, target, version = parts
            headers: list[tuple[str, str]] = []
            host_header: str | None = None
            for line in lines[1:]:
                if ":" not in line:
                    continue
                name, value = line.split(":", 1)
                name_stripped, value_stripped = name.strip(), value.strip()
                headers.append((name_stripped, value_stripped))
                if name_stripped.lower() == "host":
                    host_header = value_stripped

            policy = self._policy
            phase = self._phase

            if method.upper() == "CONNECT":
                upstream_writer = await self._handle_connect(reader, writer, target, policy, phase)
            else:
                upstream_writer = await self._handle_http(
                    reader, writer, method, target, version, headers, host_header, policy, phase
                )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.debug("EgressProxy connection error: %r", exc)
            with contextlib.suppress(Exception):
                await self._send_error(writer, 502, "Bad Gateway", f"Proxy error: {type(exc).__name__}")
        finally:
            if upstream_writer is not None:
                with contextlib.suppress(Exception):
                    upstream_writer.close()
                    await upstream_writer.wait_closed()
            with contextlib.suppress(Exception):
                writer.close()
                await writer.wait_closed()
            if task is not None:
                self._handlers.discard(task)

    async def _handle_connect(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        target: str,
        policy: NetworkPolicy,
        phase: str,
    ) -> asyncio.StreamWriter | None:
        authority = _parse_connect_authority(target)
        if authority is None:
            await self._send_error(writer, 400, "Bad Request", f"Invalid CONNECT target: {target!r}")
            return None
        host, port = authority
        upstream = self._select_upstream_proxy("https", host)
        allowed, reason, addrinfos = await self._resolve_and_check(
            policy, host, port, allow_unresolved=upstream is not None
        )
        if not allowed:
            self._record(phase=phase, method="CONNECT", host=host, port=port, allowed=False, reason=reason)
            status = 502 if reason.startswith("dns_") else 403
            phrase = "Bad Gateway" if status == 502 else "Forbidden"
            await self._send_error(
                writer,
                status,
                phrase,
                f"Egress denied for {host}:{port} ({reason})",
                denied_reason=reason,
            )
            return None

        # Tell the client the tunnel is open, then inspect TLS ClientHello SNI before dialing upstream.
        writer.write(b"HTTP/1.1 200 Connection Established\r\n\r\n")
        await asyncio.wait_for(writer.drain(), timeout=_HEADER_TIMEOUT_S)

        buffered, sni = await _peek_client_hello(reader)
        if sni is not None and sni != host:
            # Verify the TLS SNI itself against the policy (prevents CONNECT allowed.com + SNI blocked.com).
            sni_allowed, sni_reason = policy.permits_host(sni)
            if not sni_allowed or policy.mode == "allowlist":
                deny_reason = f"sni_mismatch:{sni}" if sni_allowed else f"sni_{sni_reason}"
                self._record(
                    phase=phase,
                    method="CONNECT",
                    host=sni,
                    port=port,
                    allowed=False,
                    reason=deny_reason,
                    sni=sni,
                )
                return None

        try:
            if upstream is not None:
                upstream_reader, upstream_writer = await self._dial_connect_via_upstream(upstream, host, port)
            else:
                upstream_reader, upstream_writer = await self._dial(addrinfos)
        except Exception as exc:
            self._record(
                phase=phase,
                method="CONNECT",
                host=host,
                port=port,
                allowed=True,
                reason=f"upstream_connect_error:{type(exc).__name__}",
                sni=sni,
            )
            return None

        self._record(phase=phase, method="CONNECT", host=host, port=port, allowed=True, reason="allowed", sni=sni)
        if buffered:
            upstream_writer.write(buffered)
            await asyncio.wait_for(upstream_writer.drain(), timeout=_IO_TIMEOUT_S)
        await _relay(reader, writer, upstream_reader, upstream_writer)
        return upstream_writer

    async def _handle_http(
        self,
        reader: asyncio.StreamReader,
        writer: asyncio.StreamWriter,
        method: str,
        target: str,
        version: str,
        headers: list[tuple[str, str]],
        host_header: str | None,
        policy: NetworkPolicy,
        phase: str,
    ) -> asyncio.StreamWriter | None:
        parsed = _parse_http_target(target, host_header)
        if parsed is None:
            await self._send_error(writer, 400, "Bad Request", f"Unsupported proxy target: {target!r}")
            return None
        scheme, host, port, origin_path = parsed
        if scheme != "http":
            await self._send_error(writer, 400, "Bad Request", "Use CONNECT for HTTPS targets")
            return None

        # Reject contradictory Host headers (prevents HTTP Host header smuggling).
        if host_header is not None:
            hdr_auth = _parse_connect_authority(host_header)
            if hdr_auth is not None and hdr_auth[0] != host:
                hdr_allowed, hdr_reason = policy.permits_host(hdr_auth[0])
                if not hdr_allowed or policy.mode == "allowlist":
                    deny_reason = f"host_header_mismatch:{hdr_auth[0]}" if hdr_allowed else f"host_header_{hdr_reason}"
                    self._record(
                        phase=phase, method=method, host=hdr_auth[0], port=port, allowed=False, reason=deny_reason
                    )
                    await self._send_error(
                        writer,
                        403,
                        "Forbidden",
                        f"Egress denied for Host header {hdr_auth[0]} ({deny_reason})",
                        denied_reason=deny_reason,
                    )
                    return None

        upstream = self._select_upstream_proxy("http", host)
        allowed, reason, addrinfos = await self._resolve_and_check(
            policy, host, port, allow_unresolved=upstream is not None
        )
        if not allowed:
            self._record(phase=phase, method=method, host=host, port=port, allowed=False, reason=reason)
            status = 502 if reason.startswith("dns_") else 403
            phrase = "Bad Gateway" if status == 502 else "Forbidden"
            await self._send_error(
                writer,
                status,
                phrase,
                f"Egress denied for {host}:{port} ({reason})",
                denied_reason=reason,
            )
            return None

        try:
            if upstream is not None:
                upstream_reader, upstream_writer = await self._dial_upstream_proxy(upstream)
            else:
                upstream_reader, upstream_writer = await self._dial(addrinfos)
        except Exception as exc:
            await self._send_error(writer, 502, "Bad Gateway", f"Upstream connection failed: {type(exc).__name__}")
            return None

        self._record(phase=phase, method=method, host=host, port=port, allowed=True, reason="allowed")

        # Forward origin-form request directly (or absolute-form to an upstream HTTP proxy) with hop-by-hop
        # headers stripped and Connection: close for clean framing.
        if upstream is not None:
            host_part = f"[{host}]" if ":" in host else host
            authority = host_part if port == 80 else f"{host_part}:{port}"
            req_target = f"http://{authority}{origin_path}"
        else:
            req_target = origin_path
        out_lines = [f"{method} {req_target} {version}"]
        has_host = False
        for name, value in headers:
            lower = name.lower()
            if lower in _HOP_BY_HOP_HEADERS:
                continue
            if lower == "host":
                has_host = True
            out_lines.append(f"{name}: {value}")
        if not has_host:
            host_value = f"[{host}]" if ":" in host else host
            if port != 80:
                host_value = f"{host_value}:{port}"
            out_lines.append(f"Host: {host_value}")
        if upstream is not None:
            if upstream.auth_header:
                out_lines.append(f"Proxy-Authorization: {upstream.auth_header}")
            out_lines.append("Proxy-Connection: close")
        out_lines.append("Connection: close")
        upstream_writer.write(("\r\n".join(out_lines) + "\r\n\r\n").encode("iso-8859-1"))
        await asyncio.wait_for(upstream_writer.drain(), timeout=_HEADER_TIMEOUT_S)

        # Forward request body if Content-Length is present, then stream response back to client.
        content_length = 0
        for name, value in headers:
            if name.lower() == "content-length":
                with contextlib.suppress(ValueError):
                    content_length = max(0, int(value))
                break
        if content_length > 0:
            remaining = content_length
            while remaining > 0:
                chunk = await asyncio.wait_for(reader.read(min(65536, remaining)), timeout=_IO_TIMEOUT_S)
                if not chunk:
                    break
                upstream_writer.write(chunk)
                await asyncio.wait_for(upstream_writer.drain(), timeout=_IO_TIMEOUT_S)
                remaining -= len(chunk)

        while True:
            chunk = await asyncio.wait_for(upstream_reader.read(65536), timeout=_IO_TIMEOUT_S)
            if not chunk:
                break
            writer.write(chunk)
            await asyncio.wait_for(writer.drain(), timeout=_IO_TIMEOUT_S)
        return upstream_writer


class EnvOverlaySandbox:
    """Thin transparent ``Sandbox`` wrapper that injects default env vars (e.g. proxy env) into every ``exec`` call.

    When ``route_name`` is given (default ``"egress"``), the proxy URL is read live from ``sandbox.routes[route_name]``
    on every ``exec`` call so port changes after :meth:`ensure_routes` take effect automatically.  Optional methods
    (``exec_as``, ``kill_processes``, ``keep_processes``) are only exposed when the underlying sandbox defines them.
    """

    def __init__(
        self,
        sandbox: Sandbox,
        env: Mapping[str, str] | None = None,
        *,
        route_name: str | None = None,
        extra_no_proxy: Sequence[str] = (),
        egress_proxy: EgressProxy | None = None,
        stop_proxy: bool = False,
    ) -> None:
        self.id = sandbox.id
        self.sandbox = sandbox
        self._static_env = dict(env or {})
        self._route_name = route_name
        self._extra_no_proxy = tuple(extra_no_proxy)
        self.egress_proxy = egress_proxy
        self._stop_proxy = stop_proxy

    def _effective_env(self) -> dict[str, str]:
        base = dict(self._static_env)
        if self._route_name is not None:
            route_url = (getattr(self.sandbox, "routes", None) or {}).get(self._route_name)
            if route_url:
                base.update(proxy_env(route_url, extra_no_proxy=self._extra_no_proxy))
        return base

    @property
    def routes(self) -> Mapping[str, str]:
        return getattr(self.sandbox, "routes", None) or {}

    async def ensure_routes(self) -> Mapping[str, str]:
        ensure = getattr(self.sandbox, "ensure_routes", None)
        return await ensure() if callable(ensure) else self.routes

    async def exec(
        self,
        cmd: str | list[str],
        *,
        timeout_s: float | None = None,
        env: dict[str, str] | None = None,
        cwd: str | None = None,
        stdin: bytes | None = None,
    ) -> ExecResult:
        merged = merge_proxy_env(self._effective_env(), env)
        return await self.sandbox.exec(cmd, timeout_s=timeout_s, env=merged or None, cwd=cwd, stdin=stdin)

    async def upload(self, src: str | Path, dst: str) -> None:
        await self.sandbox.upload(src, dst)

    async def download(self, src: str, dst: str | Path) -> DownloadReport | None:
        return await self.sandbox.download(src, dst)

    async def snapshot(self) -> SandboxSnapshot:
        return await self.sandbox.snapshot()

    async def stop(self) -> None:
        try:
            await self.sandbox.stop()
        finally:
            if self._stop_proxy and self.egress_proxy is not None:
                await self.egress_proxy.stop()

    def __getattr__(self, name: str) -> Any:
        if name == "exec_as":
            inner = getattr(self.sandbox, "exec_as", None)
            if not callable(inner):
                raise AttributeError(f"{type(self.sandbox).__name__} has no exec_as")

            async def _exec_as(
                user: str,
                cmd: str | list[str],
                *,
                timeout_s: float | None = None,
                env: dict[str, str] | None = None,
                cwd: str | None = None,
                stdin: bytes | None = None,
            ) -> ExecResult:
                merged = merge_proxy_env(self._effective_env(), env)
                return await inner(user, cmd, timeout_s=timeout_s, env=merged or None, cwd=cwd, stdin=stdin)

            return _exec_as
        return getattr(self.sandbox, name)


__all__ = [
    "EgressEvent",
    "EgressProxy",
    "EnvOverlaySandbox",
    "merge_proxy_env",
    "proxy_env",
]
