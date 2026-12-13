from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Protocol
from urllib.parse import parse_qs, quote, urljoin, urlsplit

from bs4 import BeautifulSoup

from taskpaw.web.extract import parse_offline
from taskpaw.web.security import NetworkPolicyError, normalize_url, validate_url_text
from taskpaw.web.state import WebTask
from taskpaw.web.transport import WebLimits, request_web, validate_deadline

_SEARCH_URL = "https://html.duckduckgo.com/html/"
_DDG_HOSTS = {"duckduckgo.com", "www.duckduckgo.com", "html.duckduckgo.com"}


@dataclass(frozen=True, slots=True)
class SearchResult:
    title: str
    url: str
    snippet: str
    source_id: str = ""
    provider: str = "duckduckgo"


class SearchProvider(Protocol):
    async def search(self, query: str, task: WebTask, limits: WebLimits) -> list[SearchResult]: ...


class DuckDuckGoSearchProvider:
    async def search(self, query: str, task: WebTask, limits: WebLimits) -> list[SearchResult]:
        encoded = quote(query)
        if len(encoded) > 8000:
            raise NetworkPolicyError("INVALID_INPUT", "Encoded search query is too long.")
        response = await request_web(
            f"{_SEARCH_URL}?q={encoded}",
            limits=limits,
            task=task,
            provider="duckduckgo",
        )
        if response.content_type not in {"text/html", "application/xhtml+xml"}:
            raise NetworkPolicyError("PARSE_ERROR", "Unrecognized DuckDuckGo response type.")
        return await parse_offline(
            _parse_duckduckgo, response.text, timeout=limits.request_deadline
        )


_PROVIDER: SearchProvider = DuckDuckGoSearchProvider()


async def search_web(
    query: str,
    max_results: int = 5,
    timeout: float | None = None,
    *,
    task: WebTask | None = None,
) -> list[SearchResult]:
    if task is None:
        task = WebTask()
    limits = task.config
    task.reserve_call("search")
    if not isinstance(query, str) or not query.strip() or len(query) > 1000:
        raise NetworkPolicyError("INVALID_INPUT", "Search requires a query of 1–1000 characters.")
    if any(0xD800 <= ord(char) <= 0xDFFF for char in query):
        raise NetworkPolicyError("INVALID_INPUT", "Search query contains invalid Unicode.")
    if type(max_results) is not int or not 1 <= max_results <= limits.max_search_results:
        raise NetworkPolicyError(
            "INVALID_INPUT",
            f"max_results must be an integer from 1 to {limits.max_search_results}.",
        )
    if timeout is not None:
        limits = replace(
            limits, request_deadline=min(limits.request_deadline, validate_deadline(timeout))
        )
    results: list[SearchResult] = []
    seen: set[str] = set()
    async with task.slots:
        candidates = await _PROVIDER.search(query, task, limits)
    for result in candidates:
        try:
            url = normalize_url(result.url)
        except NetworkPolicyError:
            continue
        key = str(url)
        if key in seen:
            continue
        seen.add(key)
        results.append(replace(result, url=key, source_id=task.register(url)))
        if len(results) == max_results:
            break
    return results


def _parse_duckduckgo(raw_html: str) -> list[SearchResult]:
    soup = BeautifulSoup(raw_html, "html.parser")
    results: list[SearchResult] = []
    for row in soup.select(".result, .web-result", limit=100):
        link = row.select_one("a.result__a[href]")
        if link is None or not (title := link.get_text(" ", strip=True)):
            continue
        try:
            url = _normalize_duckduckgo_url(link["href"])
        except NetworkPolicyError:
            continue
        snippet = row.select_one(".result__snippet")
        results.append(
            SearchResult(
                title[:300], url, snippet.get_text(" ", strip=True)[:800] if snippet else ""
            )
        )
    if results or soup.select_one(".no-results, .no-results__message, #no-results"):
        return results
    raise NetworkPolicyError("PARSE_ERROR", "Unrecognized DuckDuckGo search results page.")


def _normalize_duckduckgo_url(raw: str) -> str:
    validate_url_text(raw)
    target = normalize_url(urljoin(_SEARCH_URL, raw))
    parts = urlsplit(str(target))
    if parts.hostname in _DDG_HOSTS and parts.path in {"/l", "/l/"}:
        try:
            destinations = parse_qs(parts.query, max_num_fields=64).get("uddg", [])
        except ValueError as exc:
            raise NetworkPolicyError("INVALID_URL", "Invalid DuckDuckGo result link.") from exc
        if len(destinations) == 1:
            return str(normalize_url(destinations[0]))
        raise NetworkPolicyError("INVALID_URL", "Invalid DuckDuckGo result link.")
    if raw.startswith(("/", ".", "?", "#")) and not raw.startswith("//"):
        raise NetworkPolicyError("INVALID_URL", "Invalid DuckDuckGo result link.")
    return str(normalize_url(raw if not raw.startswith("//") else str(target)))
