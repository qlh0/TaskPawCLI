import asyncio
from unittest.mock import AsyncMock

import pytest

from taskpaw.web.extract import extract_html
from taskpaw.web.fetch import fetch_page
from taskpaw.web.security import NetworkPolicyError
from taskpaw.web.state import WebTask
from taskpaw.web.transport import WebResponse


@pytest.mark.parametrize(
    "body,expected",
    [
        (
            """<nav>Menu</nav><article><h1>News</h1><p>Local story.</p><div class='ads'>Ad</div>
        </article><aside>Sidebar</aside><footer>Footer</footer>""",
            ["# News", "Local story."],
        ),
        (
            """<main><h2>Usage</h2><ul><li>Install</li></ul><pre><code>run()</code></pre>
        <table><tr><th>Name</th></tr><tr><td>Value</td></tr></table>
        <a href='/docs'>Documentation</a><a href='javascript:alert(1)'>Unsafe</a>
        <script>runRemote()</script><img src='https://example.net/x' alt='Pixel'></main>""",
            [
                "## Usage",
                "* Install",
                "```\nrun()\n```",
                "| Name |",
                "| Value |",
                "[Documentation](https://example.com/docs)",
            ],
        ),
        (
            "<div><h2>Guide</h2><p>Body without a semantic container.</p></div>",
            ["## Guide", "Body without"],
        ),
    ],
)
def test_local_html_markdown_fixtures(body, expected):
    result = extract_html(
        f"<html><head><title>Title</title></head><body>{body}</body></html>",
        "https://example.com/page",
    )
    assert result.title == "Title" and result.method == "dom_markdown"
    assert all(text in result.content for text in expected)
    assert all(
        text not in result.content
        for text in (
            "Menu",
            ">Ad",
            "Sidebar",
            "Footer",
            "javascript:",
            "runRemote",
            "example.net",
        )
    )


def test_plain_text_truncation_and_empty_result(monkeypatch):
    url = "https://example.com/"
    task = WebTask.from_user(url)
    request = AsyncMock(
        side_effect=[
            WebResponse(url, "text/plain", "abc\n123"),
            WebResponse(url, "text/html", "<script>no()</script>"),
        ]
    )
    monkeypatch.setattr("taskpaw.web.fetch.request_web", request)
    result = asyncio.run(fetch_page(url, 5, task=task))
    assert result.content == "abc\n1" and result.truncated
    assert result.fetched_at.tzinfo is not None and result.source_id == task.sources[url]
    assert result.extraction_method == "plain_text"
    with pytest.raises(NetworkPolicyError) as error:
        asyncio.run(fetch_page(url, task=task))
    assert error.value.code == "EMPTY_CONTENT"


def test_deep_markup_uses_bounded_text_fallback():
    result = extract_html("<div>" * 60 + "Body" + "</div>" * 60, "https://example.com")
    assert result.method == "dom_text" and result.warning
    assert result.content == "Body"
