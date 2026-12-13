from __future__ import annotations

import asyncio
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from threading import BoundedSemaphore
from typing import TypeVar
from urllib.parse import urljoin

from bs4 import BeautifulSoup, Tag
from markdownify import MarkdownConverter

from taskpaw.web.security import NetworkPolicyError, normalize_url, validate_url_text

_NOISE = (
    "script, style, nav, aside, footer, noscript, template, iframe, svg, img, video, audio, "
    "object, embed, form, [hidden], [aria-hidden='true'], [role='navigation'], "
    "[role='complementary'], .advertisement, .ads, .ad, .sidebar, #sidebar, .cookie-banner"
)
_MAX_TAGS = 6000
_MAX_DEPTH = 48
_PARSERS = ThreadPoolExecutor(max_workers=4, thread_name_prefix="taskpaw-web-parse")
_PARSER_SLOTS = BoundedSemaphore(4)
_Parsed = TypeVar("_Parsed")


@dataclass(frozen=True, slots=True)
class Extraction:
    title: str
    content: str
    method: str
    warning: str | None = None


async def parse_offline(
    parser: Callable[..., _Parsed],
    *args: str,
    timeout: float,
) -> _Parsed:
    if not _PARSER_SLOTS.acquire(blocking=False):
        raise NetworkPolicyError("PARSE_ERROR", "Web parser is busy.")
    job = _PARSERS.submit(parser, *args)
    job.add_done_callback(lambda _: _PARSER_SLOTS.release())
    try:
        async with asyncio.timeout(timeout):
            return await asyncio.wrap_future(job)
    except TimeoutError as exc:
        raise NetworkPolicyError("TIMEOUT", "Web parsing timed out.") from exc
    except NetworkPolicyError:
        raise
    except (ValueError, AssertionError, RecursionError) as exc:
        raise NetworkPolicyError("PARSE_ERROR", "Web content could not be parsed.") from exc


def extract_html(raw: str, url: str) -> Extraction:
    # The standard HTML parser has no external entity or resource loader.
    soup = BeautifulSoup(raw, "html.parser")
    heading = soup.title or soup.find("h1")
    title = heading.get_text(" ", strip=True)[:300] if heading else ""
    for tag in soup.select(f"head, {_NOISE}"):
        if tag.parent is not None:
            tag.decompose()
    root = _body(soup)
    if _bounded_tree(root):
        for link in root.find_all("a", href=True):
            try:
                href = link["href"]
                validate_url_text(href)
                link["href"] = str(normalize_url(urljoin(url, href)))
                link.attrs.pop("title", None)
            except NetworkPolicyError:
                del link["href"]
        converter = MarkdownConverter(heading_style="ATX", table_infer_header=True)
        try:
            markdown = converter.convert_soup(root)
        except (ValueError, RecursionError):
            markdown = ""
        if markdown.strip():
            return Extraction(title, markdown.strip(), "dom_markdown")
    fallback = root.get_text("\n", strip=True)
    if fallback.strip():
        return Extraction(title, fallback, "dom_text", "Markdown conversion unavailable.")
    raise NetworkPolicyError("EMPTY_CONTENT", "Web page has no usable body content.")


def _body(soup: BeautifulSoup) -> Tag:
    candidates = soup.select("article, main, [role='main']", limit=25)
    if not candidates:
        return soup.body or soup

    def score(tag: Tag) -> int:
        text_size = len(tag.get_text(" ", strip=True))
        link_size = sum(len(link.get_text(" ", strip=True)) for link in tag.find_all("a"))
        return text_size - link_size + 40 * len(tag.find_all(["p", "pre"], limit=30))

    preferred = max(candidates, key=score)
    return preferred if score(preferred) > 0 else soup.body or soup


def _bounded_tree(root: Tag) -> bool:
    stack = [(iter(root.children), 0)]
    count = 0
    while stack:
        children, depth = stack[-1]
        child = next(children, None)
        if child is None:
            stack.pop()
        elif isinstance(child, Tag):
            count += 1
            if count > _MAX_TAGS or depth >= _MAX_DEPTH:
                return False
            stack.append((iter(child.children), depth + 1))
    return True
