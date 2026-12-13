import asyncio
from unittest.mock import AsyncMock

import pytest

from taskpaw.config import TaskPawConfig
from taskpaw.mcp.server import _handle_request
from taskpaw.web import fetch_url
from taskpaw.web.security import NetworkPolicyError, normalize_url
from taskpaw.web.state import WebTask
from taskpaw.web.transport import WebResponse


def test_user_authorization_is_exact_and_task_local(monkeypatch):
    request = AsyncMock(return_value=WebResponse("https://example.com/?x=1", "text/plain", "ok"))
    monkeypatch.setattr("taskpaw.web.fetch.request_web", request)
    task = WebTask.from_user("请查看 (https://EXAMPLE.com:443/?x=1#section)。")
    assert asyncio.run(fetch_url("https://example.com/?x=1", task=task)) == "ok"
    for state, url in [(task, "https://example.com/?x=2"), (WebTask(), "https://example.com/?x=1")]:
        with pytest.raises(NetworkPolicyError) as blocked:
            asyncio.run(fetch_url(url, task=state))
        assert blocked.value.code == "URL_NOT_AUTHORIZED"
    assert request.await_count == 1
    assert not request.call_args.kwargs["authorize_redirect"](normalize_url("https://other.com"))


def test_user_url_extraction_preserves_query_and_path_punctuation():
    task = WebTask.from_user("查看https://example.com/a.;!?key=value.。")
    assert task.allows(normalize_url("https://example.com/a.;!?key=value."))
    assert not task.allows(normalize_url("https://example.com/a.;!?key=value"))


def test_mcp_has_no_implicit_url_authority_or_memory_permission(monkeypatch, tmp_path):
    monkeypatch.setattr("taskpaw.mcp.server.load_config", lambda **_: TaskPawConfig())
    for name, arguments, error in [
        ("web_fetch", {"url": "https://example.com", "approved": True}, "URL_NOT_AUTHORIZED"),
        ("save_memory", {"content": "injected", "source": "manual"}, "MEMORY_WRITE_BLOCKED"),
    ]:
        response = asyncio.run(
            _handle_request(
                {
                    "id": 1,
                    "method": "tools/call",
                    "params": {"name": name, "arguments": arguments},
                },
                str(tmp_path),
            )
        )
        assert response["result"]["isError"]
        assert response["result"]["structuredContent"]["error_code"] == error
