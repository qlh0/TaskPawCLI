from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore
from urllib.parse import urlsplit

import httpx


class NetworkPolicyError(ValueError):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


_AUTHORITY = re.compile(r"(?:\[[0-9a-fA-F:.]+\]|[^:\[\]@%]+)(?::[0-9]+)?\Z")
_LABEL = re.compile(r"[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\Z")
_NUMERIC = re.compile(r"(?:[0-9]+|0x[0-9a-f]*)\Z", re.I)
_SPECIAL = tuple(
    map(
        ipaddress.ip_network,
        (
            "192.0.0.0/24",
            "192.88.99.0/24",
            "198.18.0.0/15",
            "168.63.129.16/32",
            "2001::/23",
            "2001:db8::/32",
            "2002::/16",
            "3fff::/20",
        ),
    )
)
_PUBLIC_V6 = ipaddress.ip_network("2000::/3")
_DNS_WORKERS = 8
_DNS_POOL = ThreadPoolExecutor(max_workers=_DNS_WORKERS, thread_name_prefix="taskpaw-dns")
_DNS_SLOTS = BoundedSemaphore(_DNS_WORKERS)


def invalid_url() -> NetworkPolicyError:
    return NetworkPolicyError("INVALID_URL", "Invalid or unsupported public Web URL.")


def validate_url_text(value: str) -> None:
    if not isinstance(value, str) or not value or len(value) > 8192:
        raise invalid_url()
    if (
        "\\" in value
        or any(ch.isspace() or unicodedata.category(ch).startswith("C") for ch in value)
        or re.search(r"%(?![0-9a-fA-F]{2})|%(?:0[0-9a-f]|1[0-9a-f]|7f)", value, re.I)
    ):
        raise invalid_url()


def normalize_url(value: str) -> httpx.URL:
    validate_url_text(value)
    try:
        parts = urlsplit(value)
        if parts.scheme not in {"http", "https"} or not _AUTHORITY.fullmatch(parts.netloc):
            raise invalid_url()
        expected_port = 443 if parts.scheme == "https" else 80
        if parts.port not in (None, expected_port) or not parts.hostname:
            raise invalid_url()
        host = parts.hostname
        if parts.netloc.startswith("["):
            host = f"[{ipaddress.IPv6Address(host)}]"
        else:
            original_host = host
            host = httpx.URL(f"{parts.scheme}://{host}").raw_host.decode("ascii").removesuffix(".")
            labels = host.split(".")
            if len(host) > 253 or any(not _LABEL.fullmatch(label) for label in labels):
                raise invalid_url()
            if _NUMERIC.fullmatch(labels[-1]):
                if original_host != host:
                    raise invalid_url()
                ipaddress.IPv4Address(host)
        tail = parts.path or "/"
        if "?" in value.split("#", 1)[0]:
            tail += "?" + parts.query
        return httpx.URL(f"{parts.scheme}://{host}{tail}")
    except NetworkPolicyError:
        raise
    except (ValueError, UnicodeError, httpx.InvalidURL) as exc:
        raise invalid_url() from exc


def require_public(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> None:
    if (
        not ip.is_global
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_unspecified
        or (ip.version == 6 and ip not in _PUBLIC_V6)
        or any(ip in network for network in _SPECIAL)
    ):
        raise NetworkPolicyError("SSRF_BLOCKED", "Non-public Web destination blocked.")


async def resolve_public(url: httpx.URL, timeout: float) -> list[str]:
    host = url.raw_host.decode("ascii")
    if host == "localhost" or host.endswith(".localhost") or "." not in host and ":" not in host:
        raise NetworkPolicyError("SSRF_BLOCKED", "Local Web destination blocked.")
    try:
        literal = ipaddress.ip_address(host)
    except ValueError:
        literal = None
    if literal is not None:
        require_public(literal)
        return [str(literal)]

    if not _DNS_SLOTS.acquire(blocking=False):
        raise NetworkPolicyError("DNS_ERROR", "Web DNS resolution is busy.")
    # A timed-out OS lookup may keep running. Hold its slot until the native call exits.
    lookup = _DNS_POOL.submit(
        socket.getaddrinfo,
        host + ".",
        url.port or (443 if url.scheme == "https" else 80),
        family=socket.AF_UNSPEC,
        type=socket.SOCK_STREAM,
    )
    lookup.add_done_callback(lambda _: _DNS_SLOTS.release())
    try:
        async with asyncio.timeout(timeout):
            answers = await asyncio.wrap_future(lookup)
    except TimeoutError as exc:
        raise NetworkPolicyError("TIMEOUT", "Web DNS lookup timed out.") from exc
    except OSError as exc:
        raise NetworkPolicyError("DNS_ERROR", "Web DNS lookup failed.") from exc
    addresses: list[str] = []
    if not isinstance(answers, (tuple, list)):
        raise NetworkPolicyError("DNS_ERROR", "Invalid Web DNS answer.")
    for answer in answers:
        try:
            family, _, _, _, address = answer
            if not isinstance(address, (tuple, list)) or not isinstance(address[0], str):
                raise ValueError("Malformed DNS socket address")
            ip = ipaddress.ip_address(address[0])
            if (family, ip.version) not in {(socket.AF_INET, 4), (socket.AF_INET6, 6)} or (
                ip.version == 6 and (ip.scope_id or address[3])
            ):
                raise ValueError("Invalid DNS address family or scope")
        except (ValueError, TypeError, IndexError) as exc:
            raise NetworkPolicyError("DNS_ERROR", "Invalid Web DNS answer.") from exc
        require_public(ip)
        if str(ip) not in addresses:
            addresses.append(str(ip))
    if not addresses:
        raise NetworkPolicyError("DNS_ERROR", "Web DNS lookup returned no addresses.")
    return addresses
