from __future__ import annotations

import asyncio
import logging
import random
import re
import ssl
from collections.abc import Callable
from contextlib import aclosing
from dataclasses import dataclass
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from math import isfinite
from time import monotonic
from urllib.parse import urljoin, urlsplit

import httpx

from taskpaw.config import WebConfig as WebLimits
from taskpaw.web.security import (
    NetworkPolicyError,
    normalize_url,
    resolve_public,
    validate_url_text,
)
from taskpaw.web.state import WebTask

_TYPES = {"text/html", "application/xhtml+xml", "text/plain", "text/markdown"}
_REDIRECTS = {301, 302, 303, 307, 308}
_TRANSIENT = {429, 500, 502, 503, 504}
_LOG = logging.getLogger(__name__)


DEFAULT_LIMITS = WebLimits()


@dataclass(frozen=True, slots=True)
class WebResponse:
    final_url: str
    content_type: str
    text: str


class _TransientResponse(NetworkPolicyError):
    def __init__(self, status: int, retry_after: str):
        code = "RATE_LIMITED" if status == 429 else "HTTP_ERROR"
        super().__init__(code, f"Web server returned HTTP {status}.")
        self.delay = _retry_after(retry_after)


def validate_deadline(timeout: float) -> float:
    if type(timeout) not in {int, float} or not 0 < timeout <= 15 or not isfinite(timeout):
        raise NetworkPolicyError("INVALID_INPUT", "Invalid Web request deadline.")
    return timeout


def origin(url: httpx.URL) -> tuple[str, bytes, int | None]:
    return url.scheme, url.raw_host, url.port


async def request_web(
    url: str,
    *,
    limits: WebLimits = DEFAULT_LIMITS,
    authorize_redirect: Callable[[httpx.URL], bool] | None = None,
    task: WebTask | None = None,
    provider: str = "local",
) -> WebResponse:
    if task is None:
        task = WebTask(limits)
    started = monotonic()
    outcome = "OK"
    try:
        return await _request_web(url, limits, authorize_redirect, task)
    except NetworkPolicyError as exc:
        outcome = exc.code
        raise
    except asyncio.CancelledError:
        outcome = "CANCELLED"
        raise
    finally:
        _LOG.info(
            "tool=%s provider=%s outcome=%s elapsed_ms=%d task_attempts=%d task_bytes=%d",
            "web_search" if provider == "duckduckgo" else "web_fetch",
            provider,
            outcome,
            (monotonic() - started) * 1000,
            task.attempts,
            task.bytes_received,
        )


async def _request_web(
    url: str,
    limits: WebLimits,
    authorize_redirect: Callable[[httpx.URL], bool] | None,
    task: WebTask,
) -> WebResponse:
    current = normalize_url(url)
    retried = False
    try:
        async with asyncio.timeout(limits.request_deadline):
            for hop in range(limits.max_redirects + 1):
                address_index = 0
                while True:
                    try:
                        task.reserve_attempt()
                        addresses = await resolve_public(current, limits.connect_timeout)
                        ip = addresses[min(address_index, len(addresses) - 1)]
                        response = await _request_hop(current, ip, limits, task)
                        break
                    except (NetworkPolicyError, httpx.RequestError) as exc:
                        delay = _retry_delay(exc)
                        if retried or delay is None:
                            raise
                        retried = True
                        address_index += 1
                        await asyncio.sleep(delay)
                if isinstance(response, WebResponse):
                    return response
                if hop == limits.max_redirects:
                    break
                target = _redirect_url(current, response)
                if current.scheme == "https" and target.scheme == "http":
                    break
                if origin(current) != origin(target) and (
                    authorize_redirect is None or not authorize_redirect(target)
                ):
                    break
                current = target
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise NetworkPolicyError("TIMEOUT", "Web request timed out.") from exc
    except httpx.RequestError as exc:
        if _tls_failure(exc):
            raise NetworkPolicyError(
                "TLS_ERROR", "Web TLS validation or handshake failed."
            ) from exc
        raise NetworkPolicyError("NETWORK_ERROR", "Web connection failed.") from exc
    raise NetworkPolicyError("REDIRECT_BLOCKED", "Web redirect blocked by policy.")


def _redirect_url(current: httpx.URL, location: str) -> httpx.URL:
    validate_url_text(location)
    try:
        parts = urlsplit(location)
        if (parts.scheme or location.startswith("//")) and not parts.netloc:
            raise ValueError("Redirect authority is missing")
        return normalize_url(urljoin(str(current), location))
    except NetworkPolicyError:
        raise
    except ValueError as exc:
        raise NetworkPolicyError("INVALID_URL", "Invalid Web redirect URL.") from exc


async def _request_hop(
    url: httpx.URL, ip: str, limits: WebLimits, task: WebTask
) -> WebResponse | str:
    # A fresh transport per hop makes connection and cookie reuse impossible.
    # httpcore uses sni_hostname for both SNI and certificate hostname validation.
    request = httpx.Request(
        "GET",
        url.copy_with(host=ip),
        headers={
            "Host": url.netloc.decode("ascii"),
            "User-Agent": "TaskPawCLI/0.1.0",
            "Accept-Encoding": "identity",
        },
        extensions={
            "sni_hostname": url.raw_host.decode("ascii"),
            "timeout": {
                "connect": limits.connect_timeout,
                "read": limits.read_timeout,
                "write": limits.connect_timeout,
                "pool": limits.connect_timeout,
            },
        },
    )
    async with (
        httpx.AsyncHTTPTransport(verify=True, trust_env=False) as transport,
        aclosing(await transport.handle_async_request(request)) as response,
    ):
        if response.status_code in _REDIRECTS:
            locations = response.headers.get_list("location")
            if len(locations) != 1:
                raise NetworkPolicyError("REDIRECT_BLOCKED", "Invalid Web redirect.")
            return locations[0]
        if response.status_code in _TRANSIENT:
            raise _TransientResponse(response.status_code, response.headers.get("retry-after", ""))
        if not response.is_success:
            raise NetworkPolicyError(
                "HTTP_ERROR", f"Web server returned HTTP {response.status_code}.",
            )
        return await _read_response(url, response, limits, task)


async def _read_response(
    url: httpx.URL,
    response: httpx.Response,
    limits: WebLimits,
    task: WebTask,
) -> WebResponse:
    kind = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    disposition = response.headers.get("content-disposition", "").partition(";")[0].strip().lower()
    if kind not in _TYPES or disposition not in {"", "inline"}:
        raise NetworkPolicyError("UNSUPPORTED_CONTENT_TYPE", "Unsupported Web content type.")
    if response.headers.get("content-encoding", "identity").strip().lower() != "identity":
        raise NetworkPolicyError("UNSUPPORTED_ENCODING", "Compressed Web responses are disabled.")

    length = response.headers.get("content-length")
    if length is not None:
        if not re.fullmatch(r"[0-9]{1,20}", length):
            raise NetworkPolicyError("HTTP_ERROR", "Invalid Web response size header.")
        _check_size(int(length), limits)
        task.check_remaining(int(length))
    body = bytearray()
    async for chunk in response.aiter_raw():
        task.count_received(len(chunk))
        _check_size(len(body) + len(chunk), limits)
        body.extend(chunk)
    # Limit permitted codecs to text encodings with bounded expansion.
    encoding = (response.encoding or "utf-8").lower()
    if encoding not in {
        "ascii",
        "utf-8",
        "utf-8-sig",
        "utf-16",
        "utf-16le",
        "utf-16be",
        "latin-1",
        "iso-8859-1",
        "windows-1252",
        "gb18030",
        "big5",
        "shift_jis",
    }:
        encoding = "utf-8"
    try:
        decoded = body.decode(encoding, errors="replace")
    except UnicodeError:
        decoded = body.decode("utf-8", errors="replace")
    if "\x00" in decoded or decoded.count("\ufffd") > max(8, len(decoded) // 20):
        raise NetworkPolicyError("UNSUPPORTED_CONTENT_TYPE", "Web response is not readable text.")
    return WebResponse(str(url), kind, decoded)


def _check_size(size: int, limits: WebLimits) -> None:
    if size > limits.max_response_bytes:
        raise NetworkPolicyError("RESPONSE_TOO_LARGE", "Web response exceeds the transfer limit.")
    if size > limits.max_decoded_bytes:
        raise NetworkPolicyError("DECODE_LIMIT_EXCEEDED", "Web response exceeds the decoded limit.")


def _retry_delay(exc: Exception) -> float | None:
    if isinstance(exc, _TransientResponse):
        return exc.delay if exc.delay <= 2 else None
    if (
        isinstance(exc, NetworkPolicyError)
        and exc.code == "TIMEOUT"
        or (isinstance(exc, (httpx.ConnectError, httpx.TimeoutException)) and not _tls_failure(exc))
    ):
        return random.uniform(0.15, 0.30)
    return None


def _retry_after(value: str) -> float:
    if not value:
        return random.uniform(0.15, 0.30)
    try:
        if re.fullmatch(r"[0-9]{1,15}", value):
            return float(value)
        when = parsedate_to_datetime(value)
        if when.tzinfo is not None:
            return max(0.0, (when - datetime.now(UTC)).total_seconds())
    except (ValueError, OverflowError):
        pass
    return random.uniform(0.15, 0.30)


def _tls_failure(exc: BaseException) -> bool:
    pending = [exc]
    seen = set()
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, ssl.SSLError):
            return True
        pending.extend(
            error for error in (current.__cause__, current.__context__) if error is not None
        )
    return False
