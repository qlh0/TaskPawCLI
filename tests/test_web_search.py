import asyncio
from unittest.mock import AsyncMock

import pytest

from taskpaw.web.search import SearchResult, _parse_duckduckgo, search_web
from taskpaw.web.security import NetworkPolicyError, normalize_url
from taskpaw.web.state import WebTask
from taskpaw.web.transport import WebResponse


def test_duckduckgo_dom_redirect_and_snippet(monkeypatch):
    html = """
    <div class='result results_links'>
      <a href='//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fx%3D%252F'
         class='other result__a'>Article <b>one</b></a>
      <div class='result__snippet'>Useful <em>summary</em></div>
    </div>
    <div class='web-result'>
      <a class='result__a' href='https://example.org/a?uddg=https://fake.example'>Two</a>
    </div>
    """
    request = AsyncMock(return_value=WebResponse("", "text/html", html))
    monkeypatch.setattr("taskpaw.web.search.request_web", request)
    task = WebTask()
    results = asyncio.run(search_web("weather news", task=task))
    assert [(result.title, result.snippet) for result in results] == [
        ("Article one", "Useful summary"),
        ("Two", ""),
    ]
    assert [result.url for result in results] == [
        "https://example.com/a?x=%2F",
        "https://example.org/a?uddg=https://fake.example",
    ]
    assert request.call_args.args[0] == "https://html.duckduckgo.com/html/?q=weather%20news"
    assert all(task.sources[result.url] == result.source_id for result in results)
    assert not task.allows(normalize_url("https://fake.example"))


def test_deduplication_precedes_result_limit_and_does_not_authorize_hidden_links(monkeypatch):
    class FakeProvider:
        async def search(self, query, task, limits):
            return [
                SearchResult("title", url, "https://untrusted.example/")
                for url in (
                    "https://EXAMPLE.com:443/a?v=1#foo",
                    "https://example.com/a?v=1",
                    "https://example.com/a?v=2",
                    "https://example.com/a?v=3",
                )
            ]

    monkeypatch.setattr("taskpaw.web.search._PROVIDER", FakeProvider())
    task = WebTask()
    results = asyncio.run(search_web("query", 2, task=task))
    assert [result.url for result in results] == [
        "https://example.com/a?v=1",
        "https://example.com/a?v=2",
    ]
    assert list(task.sources) == [result.url for result in results]


def test_empty_results_differ_from_unrecognized_page():
    assert _parse_duckduckgo('<p class="no-results__message">No results found</p>') == []
    with pytest.raises(NetworkPolicyError) as error:
        _parse_duckduckgo("<html><h1>Please verify your browser</h1></html>")
    assert error.value.code == "PARSE_ERROR"
