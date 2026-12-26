"""
AutoSage Core Engine — Shared Outbound Network & Anti-SSRF Security Policy (SEC-07)
Provides strict URL/host/IP validation, DNS-pinned httpcore transports to eliminate
DNS-rebinding TOCTOU windows, and size-capped streaming HTTP downloads.
"""

import ipaddress
import socket
from typing import Iterable, Optional
from urllib.parse import urlparse

import anyio
import httpx
from httpcore._backends.anyio import AnyIOBackend
from httpcore._backends.sync import SyncBackend

_BLOCKED_HOSTNAMES = frozenset({
    "localhost",
    "localhost.localdomain",
    "ip6-localhost",
    "ip6-loopback",
    "metadata",
    "metadata.google.internal",
    "metadata.goog",
    "instance-data",
})

_BLOCKED_SUFFIXES = (".localhost", ".local", ".internal", ".arpa")
_NAT64_PREFIX = ipaddress.IPv6Network("64:ff9b::/96")
_6TO4_PREFIX = ipaddress.IPv6Network("2002::/16")

MAX_HTTP_CSV_BYTES = 50 * 1024 * 1024  # 50 MB


def _unwrap_ip(addr: ipaddress._BaseAddress) -> Iterable[ipaddress._BaseAddress]:
    """Yield concrete IP addresses to policy-check (unwrapping NAT64 and IPv4-mapped wrappers)."""
    if isinstance(addr, ipaddress.IPv6Address):
        if addr.ipv4_mapped is not None:
            # IPv4-mapped IPv6 represents the embedded IPv4 target directly.
            yield addr.ipv4_mapped
            return
        if addr in _NAT64_PREFIX:
            # RFC 6052 well-known NAT64 (64:ff9b::/96) carries is_reserved=True in Python's
            # stdlib; validate the embedded IPv4 destination so public DNS64 hosts succeed while
            # internal targets (e.g. 64:ff9b::127.0.0.1) remain blocked.
            yield ipaddress.IPv4Address(int(addr) & 0xFFFFFFFF)
            return
        yield addr
        if addr in _6TO4_PREFIX:
            yield ipaddress.IPv4Address((int(addr) >> 80) & 0xFFFFFFFF)
        return
    yield addr


def _prefer_direct_ip(resolved_ips: list[str]) -> str:
    """Prefer native IPv4/IPv6 over synthesized NAT64 addresses when both are returned."""
    for ip in resolved_ips:
        lit = parse_ip_literal(ip)
        if not (isinstance(lit, ipaddress.IPv6Address) and lit in _NAT64_PREFIX):
            return ip
    return resolved_ips[0]


def parse_ip_literal(host: str) -> Optional[ipaddress._BaseAddress]:
    """Parse canonical IPv4/IPv6 as well as integer/hex/octal shorthand IPv4 literals."""
    clean = (host or "").strip().strip("[]").split("%", 1)[0]
    if not clean:
        return None
    try:
        return ipaddress.ip_address(clean)
    except ValueError:
        pass
    if clean.lower().startswith("::ffff:"):
        v4_suffix = clean[7:]
        try:
            packed = socket.inet_aton(v4_suffix)
            v4 = ipaddress.IPv4Address(packed)
            return ipaddress.IPv6Address(f"::ffff:{v4}")
        except OSError:
            return None
    try:
        packed = socket.inet_aton(clean)
        return ipaddress.IPv4Address(packed)
    except OSError:
        return None


def is_disallowed_ip(ip_str: str) -> bool:
    """Return True if IP string is non-global (private, loopback, link-local, CGNAT, reserved, multicast, etc.)."""
    addr = parse_ip_literal(ip_str)
    if addr is None:
        return False
    for candidate in _unwrap_ip(addr):
        if (
            not candidate.is_global
            or candidate.is_private
            or candidate.is_loopback
            or candidate.is_link_local
            or candidate.is_multicast
            or candidate.is_reserved
            or candidate.is_unspecified
        ):
            return True
    return False


def _validate_hostname_syntax(hostname: str, *, allow_private: bool = False) -> str:
    clean = (hostname or "").strip().strip("[]").lower().rstrip(".")
    if not clean:
        raise ValueError("Outbound target hostname is required")
    if any(ch.isspace() or ch in ("@", "/", "\\", "?", "#", "\x00") for ch in clean):
        raise ValueError(f"Invalid characters in outbound hostname: {hostname!r}")
    if not allow_private:
        if clean in _BLOCKED_HOSTNAMES or clean.endswith(_BLOCKED_SUFFIXES):
            raise ValueError("Outbound requests to internal, local, or metadata hostnames are blocked")
        if is_disallowed_ip(clean):
            raise ValueError("Outbound requests to private, loopback, link-local, or non-global IP ranges are blocked")
    return clean


def resolve_and_validate_ip(
    hostname: str,
    port: Optional[int] = None,
    *,
    allow_private: bool = False,
) -> str:
    """
    Resolve `hostname` right before connecting, verify EVERY resolved IP is globally routable
    (unless `allow_private=True`), and return the single pinned IP string for the socket dial.
    Fails closed on DNS resolution failure.
    """
    clean = _validate_hostname_syntax(hostname, allow_private=allow_private)
    lit = parse_ip_literal(clean)
    if lit is not None:
        if not allow_private and is_disallowed_ip(str(lit)):
            raise ValueError("Outbound requests to private, loopback, link-local, or non-global IP ranges are blocked")
        return str(lit)

    try:
        infos = socket.getaddrinfo(clean, port or 443, type=socket.SOCK_STREAM)
    except OSError as e:
        raise ValueError(f"DNS resolution failed for outbound host '{clean}': {e}") from e

    resolved_ips: list[str] = []
    for info in infos:
        ip = info[4][0].split("%", 1)[0]
        if not allow_private and is_disallowed_ip(ip):
            raise ValueError(f"Outbound host '{clean}' resolves to a disallowed internal/private IP address")
        if ip not in resolved_ips:
            resolved_ips.append(ip)

    if not resolved_ips:
        raise ValueError(f"DNS resolution returned no addresses for outbound host '{clean}'")
    return _prefer_direct_ip(resolved_ips)


def validate_outbound_host(
    hostname: str,
    port: Optional[int] = None,
    *,
    allow_private: bool = False,
    resolve_dns: bool = True,
) -> str:
    """Validate a raw hostname/IP and optional port for database/S3/service connections."""
    if port is not None:
        p = int(port)
        if p < 1 or p > 65535:
            raise ValueError(f"Invalid port: {port}")
    clean = _validate_hostname_syntax(hostname, allow_private=allow_private)
    if resolve_dns:
        resolve_and_validate_ip(clean, port=port, allow_private=allow_private)
    return clean


def parse_authority_hosts(authority: str, default_port: int) -> list[tuple[str, int]]:
    """Parse single or comma-separated `host[:port]` authority entries, stripping any userinfo."""
    raw = (authority or "").strip()
    if "@" in raw:
        raw = raw.rsplit("@", 1)[1]
    if not raw:
        raise ValueError("Outbound URI must include a valid host")

    seeds: list[tuple[str, int]] = []
    for part in raw.split(","):
        item = part.strip()
        if not item:
            raise ValueError("Outbound URI contains an empty host entry")
        if item.startswith("["):
            end_bracket = item.find("]")
            if end_bracket == -1:
                raise ValueError(f"Malformed IPv6 authority entry: {item!r}")
            host = item[1:end_bracket]
            rest = item[end_bracket + 1 :]
            if rest:
                if not rest.startswith(":"):
                    raise ValueError(f"Malformed IPv6 port entry: {item!r}")
                port = int(rest[1:])
            else:
                port = default_port
        elif ":" in item:
            host_part, port_part = item.rsplit(":", 1)
            host = host_part
            port = int(port_part)
        else:
            host = item
            port = default_port
        if port < 1 or port > 65535:
            raise ValueError(f"Invalid port: {port}")
        seeds.append((host, port))
    return seeds


def validate_outbound_url(
    url: str,
    *,
    allow_private: bool = False,
    require_https: bool = False,
    allow_credentials: bool = False,
    resolve_dns: bool = True,
) -> str:
    """Validate an outbound HTTP/HTTPS URL against SSRF and unsafe schemes."""
    clean = (url or "").strip()
    parsed = urlparse(clean)
    allowed_schemes = ("https",) if require_https else ("http", "https")
    if parsed.scheme.lower() not in allowed_schemes or not parsed.netloc or not parsed.hostname:
        scheme_desc = "https://" if require_https else "http:// or https://"
        raise ValueError(f"Outbound URL must use a valid {scheme_desc} endpoint")
    if not allow_credentials and (parsed.username is not None or parsed.password is not None):
        raise ValueError("Outbound URL must not contain embedded userinfo credentials")

    port = parsed.port
    if port is not None and (port < 1 or port > 65535):
        raise ValueError("Outbound URL contains an invalid port")

    _validate_hostname_syntax(parsed.hostname, allow_private=allow_private)
    if resolve_dns:
        resolve_and_validate_ip(parsed.hostname, port=port or (443 if parsed.scheme.lower() == "https" else 80), allow_private=allow_private)
    return clean


class SafeSyncBackend(SyncBackend):
    """httpcore sync network backend that resolves, validates, and pins the TCP destination IP."""

    def __init__(self, *, allow_private: bool = False):
        self._allow_private = allow_private

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options=None,
    ):
        pinned_ip = resolve_and_validate_ip(host, port=port, allow_private=self._allow_private)
        return super().connect_tcp(
            pinned_ip,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


class SafeAsyncBackend(AnyIOBackend):
    """httpcore async network backend that resolves, validates, and pins the TCP destination IP."""

    def __init__(self, *, allow_private: bool = False):
        self._allow_private = allow_private

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options=None,
    ):
        pinned_ip = await anyio.to_thread.run_sync(
            lambda: resolve_and_validate_ip(host, port=port, allow_private=self._allow_private)
        )
        return await super().connect_tcp(
            pinned_ip,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


def create_safe_sync_client(*, timeout: float = 10.0, allow_private: bool = False) -> httpx.Client:
    """Create a redirect-disabled, proxy-env-disabled httpx.Client pinned against DNS rebinding."""
    transport = httpx.HTTPTransport()
    transport._pool._network_backend = SafeSyncBackend(allow_private=allow_private)
    return httpx.Client(timeout=timeout, follow_redirects=False, trust_env=False, transport=transport)


def create_safe_async_client(*, timeout: float = 45.0, allow_private: bool = False) -> httpx.AsyncClient:
    """Create a redirect-disabled, proxy-env-disabled httpx.AsyncClient pinned against DNS rebinding."""
    transport = httpx.AsyncHTTPTransport()
    transport._pool._network_backend = SafeAsyncBackend(allow_private=allow_private)
    return httpx.AsyncClient(timeout=timeout, follow_redirects=False, trust_env=False, transport=transport)


def fetch_bounded_bytes(
    client: httpx.Client,
    url: str,
    *,
    max_bytes: int = MAX_HTTP_CSV_BYTES,
) -> bytes:
    """Stream an HTTP response and abort cleanly if payload exceeds `max_bytes`."""
    with client.stream("GET", url) as resp:
        if 300 <= resp.status_code < 400:
            raise ValueError("Outbound HTTP redirects are blocked for security")
        resp.raise_for_status()
        cl = resp.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > max_bytes:
            raise ValueError(f"Remote response exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)")
        chunks: list[bytes] = []
        total = 0
        for chunk in resp.iter_bytes(chunk_size=65536):
            if not chunk:
                continue
            total += len(chunk)
            if total > max_bytes:
                raise ValueError(f"Remote response exceeds maximum allowed size ({max_bytes // (1024 * 1024)} MB)")
            chunks.append(chunk)
        return b"".join(chunks)
