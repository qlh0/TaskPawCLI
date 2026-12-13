from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from typing import Protocol

from taskpaw.web.extract import Extraction, extract_html, parse_offline
from taskpaw.web.security import NetworkPolicyError as NetworkPolicyError
from taskpaw.web.security import normalize_url
from taskpaw.web.state import WebTask, require_authorized
from taskpaw.web.transport import DEFAULT_LIMITS, WebLimits, request_web, validate_deadline


@dataclass(frozen=True, slots=True)
class FetchResult:
    title: str
    url: str
    final_url: str
    content: str
    fetched_at: datetime
    source_id: str
    content_type: str
    truncated: bool
    extraction_method: str
    quality_warning: str | None = None
    provider: str = "local"


class FetchProvider(Protocol):
    async def fetch(
        self, url: str, max_length: int, task: WebTask, limits: WebLimits
    ) -> FetchResult: ...


class LocalFetchProvider:
    async def fetch(
        self, url: str, max_length: int, task: WebTask, limits: WebLimits
    ) -> FetchResult:
        endpoint = normalize_url(url)
        source_id = require_authorized(endpoint, task)
        response = await request_web(
            str(endpoint),
            limits=limits,
            authorize_redirect=task.allows,
            task=task,
        )
        fetched_at = datetime.now(UTC)
        if response.content_type in {"text/html", "application/xhtml+xml"}:
            extracted = await parse_offline(
                extract_html,
                response.text,
                response.final_url,
                timeout=limits.request_deadline,
            )
        else:
            extracted = Extraction("", response.text, "plain_text")
        if not extracted.content.strip():
            raise NetworkPolicyError("EMPTY_CONTENT", "Web page has no usable body content.")
        return FetchResult(
            title=extracted.title,
            url=str(endpoint),
            final_url=response.final_url,
            content=extracted.content[:max_length],
            fetched_at=fetched_at,
            source_id=source_id,
            content_type=response.content_type,
            truncated=len(extracted.content) > max_length,
            extraction_method=extracted.method,
            quality_warning=extracted.warning,
        )


_PROVIDER: FetchProvider = LocalFetchProvider()


async def fetch_page(
    url: str,
    max_length: int = 10_000,
    *,
    task: WebTask | None = None,
    timeout: float | None = None,
) -> FetchResult:
    limits = task.config if task is not None else DEFAULT_LIMITS
    if task is not None:
        task.reserve_call("fetch")
    if type(max_length) is not int or not 1 <= max_length <= limits.max_fetch_chars:
        raise NetworkPolicyError(
            "INVALID_INPUT",
            f"max_length must be an integer from 1 to {limits.max_fetch_chars}.",
        )
    endpoint = normalize_url(url)
    require_authorized(endpoint, task)
    assert task is not None
    if timeout is not None:
        limits = replace(
            limits, request_deadline=min(limits.request_deadline, validate_deadline(timeout))
        )
    async with task.slots:
        return await _PROVIDER.fetch(str(endpoint), max_length, task, limits)


async def fetch_url(
    url: str,
    max_length: int = 10_000,
    timeout: float = 15.0,
    *,
    task: WebTask | None = None,
) -> str:
    """Compatibility entry point returning text instead of structured source data."""
    return display_content(await fetch_page(url, max_length, task=task, timeout=timeout))


def display_content(result: FetchResult) -> str:
    marker = "\n... [truncated]"
    if result.truncated and len(result.content) > len(marker):
        return result.content[: -len(marker)] + marker
    return result.content
