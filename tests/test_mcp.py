from __future__ import annotations

import asyncio
import json
import sys

import httpx
import pytest

from taskpaw.config import load_config
from taskpaw.entrypoints.repl import _count_mcp_servers
from taskpaw.mcp import McpClientManager
from taskpaw.mcp.server import _handle_request
from taskpaw.tools.base import ToolContext


@pytest.fixture(autouse=True)
def isolated_mcp_home(tmp_path, monkeypatch):
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("USERPROFILE", str(home))


def test_mcp_tools_list(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))

    async def run():
        return await _handle_request(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}},
            str(tmp_path),
        )

    response = asyncio.run(run())
    tools = response["result"]["tools"]
    assert any(tool["name"] == "read_file" for tool in tools)
    assert any(tool["name"] == "execute_command" for tool in tools)


def test_mcp_client_registers_and_calls_stdio_tool(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    server = tmp_path / "fake_mcp_server.py"
    lifecycle = tmp_path / "lifecycle.txt"
    monkeypatch.setenv("MODEL_API_SECRET", "parent-only")
    monkeypatch.setenv("MOCK_MCP_TOKEN", "explicit-only")
    server.write_text(
        """
import atexit
import os
import sys
from pathlib import Path
from mcp.server.fastmcp import FastMCP

lifecycle = Path(sys.argv[1])

def mark(event):
    with lifecycle.open("a", encoding="utf-8") as file:
        print(event, file=file)

mark("start")
atexit.register(mark, "stop")
assert "MODEL_API_SECRET" not in os.environ
assert os.environ["SERVER_TOKEN"] == "explicit-only"
assert os.environ["PATH"]
mcp = FastMCP("fake")

@mcp.tool()
def echo(text: str) -> str:
    return "echo:" + text

if __name__ == "__main__":
    mcp.run(transport="stdio")
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / ".taskpaw").mkdir()
    (tmp_path / ".taskpaw" / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "fake": {
                        "type": "stdio",
                        "command": sys.executable,
                        "args": [str(server), str(lifecycle)],
                        "env": {"SERVER_TOKEN": "${MOCK_MCP_TOKEN}"},
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    async def run():
        async with McpClientManager(tmp_path, trust_callback=lambda _: True) as manager:
            tools = await manager.load_tools()
            names = [tool.name for tool in tools]
            tool = next(item for item in tools if item.name == "mcp__fake__echo")
            config = load_config(project_root=tmp_path)
            config.policy.hitl_mode = "never"
            context = ToolContext(cwd=str(tmp_path), config=config)
            await tool.execute({"text": "first"}, context)
            # This direct transport test resets taint before the second direct tool invocation.
            context.security = type(context.security)()
            result = await tool.execute({"text": "ok"}, context)
            assert lifecycle.read_text(encoding="utf8").splitlines() == ["start"]
        await manager.close()
        assert manager.status_summary() == {"fake": "CLOSED"}
        return names, result

    names, result = asyncio.run(run())
    assert "mcp__fake__echo" in names
    assert result.content == "echo:ok"
    assert lifecycle.read_text(encoding="utf8").splitlines() == ["start", "stop"]


def test_mcp_client_suppresses_stdio_server_stderr(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    server = tmp_path / "noisy_mcp_server.py"
    server.write_text(
        """
import sys
from mcp.server.fastmcp import FastMCP

sys.stderr.write("NOISY_MCP_STARTUP\\n")
sys.stderr.flush()

mcp = FastMCP("noisy")

@mcp.tool()
def echo(text: str) -> str:
    return text

if __name__ == "__main__":
    mcp.run(transport="stdio")
""".lstrip(),
        encoding="utf-8",
    )
    (tmp_path / ".taskpaw").mkdir()
    (tmp_path / ".taskpaw" / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "noisy": {
                        "type": "stdio",
                        "command": sys.executable,
                        "args": [str(server)],
                    }
                }
            }
        ),
        encoding="utf-8",
    )

    async def run():
        async with McpClientManager(tmp_path, trust_callback=lambda _: True) as manager:
            return await manager.load_tools()

    tools = asyncio.run(run())

    assert any(tool.name == "mcp__noisy__echo" for tool in tools)
    captured = capsys.readouterr()
    assert "NOISY_MCP_STARTUP" not in captured.err


@pytest.mark.parametrize(
    "bad_response",
    [
        {"code": 1000, "msg": "身份验证失败。", "success": False, "secret": "PRIVATE"},
        {"unexpected": "PRIVATE"},
        "invalid JSON PRIVATE",
    ],
)
def test_http_error_is_concise_and_other_servers_still_load(
    tmp_path,
    monkeypatch,
    caplog,
    bad_response,
):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / ".taskpaw").mkdir()
    (tmp_path / ".taskpaw" / "mcp.json").write_text(
        json.dumps(
            {
                "mcpServers": {
                    "bad": {"url": "https://mcp.test/bad", "timeout": 1},
                    "good": {"url": "https://mcp.test/good", "timeout": 1},
                },
            }
        )
    )

    calls = []
    clients = []

    def respond(request):
        if request.url.path == "/bad":
            if isinstance(bad_response, str):
                return httpx.Response(
                    200,
                    text=bad_response,
                    headers={"content-type": "application/json"},
                )
            return httpx.Response(200, json=bad_response)
        if request.method != "POST":
            return httpx.Response(405)
        message = json.loads(request.content)
        if "id" not in message:
            return httpx.Response(202, headers={"content-type": "application/json"})
        calls.append(message["method"])
        if message["method"] == "initialize":
            result = {
                "protocolVersion": message["params"]["protocolVersion"],
                "capabilities": {"tools": {}},
                "serverInfo": {"name": "good", "version": "1"},
            }
        elif message["method"] == "tools/list":
            result = {"tools": [{"name": "echo", "inputSchema": {"type": "object"}}]}
        else:
            assert message["method"] == "tools/call"
            result = {"content": [{"type": "text", "text": "echo"}]}
        return httpx.Response(200, json={"jsonrpc": "2.0", "id": message["id"], "result": result})

    original_client = httpx.AsyncClient

    def mock_client(**kwargs):
        client = original_client(**kwargs, transport=httpx.MockTransport(respond))
        clients.append(client)
        return client

    monkeypatch.setattr("taskpaw.mcp.connection.httpx.AsyncClient", mock_client)

    async def run():
        async with McpClientManager(tmp_path, trust_callback=lambda _: True) as manager:
            tools = await manager.load_tools()
            for _ in range(2):
                assert (
                    await manager.call_server_tool(manager.specs["good"], "echo", {})
                ).content == "echo"
            return manager, tools

    manager, tools = asyncio.run(run())
    assert any(tool.name == "mcp__good__echo" for tool in tools)
    assert not any(tool.name.startswith("mcp__bad__") for tool in tools)
    assert set(manager.last_errors) == {"bad"}
    error = manager.last_errors["bad"]
    assert "check the MCP URL and credentials" in error
    if isinstance(bad_response, dict) and "code" in bad_response:
        assert "1000" in error
    assert "PRIVATE" not in error
    assert "PRIVATE" not in caplog.text
    assert "Error parsing JSON response" not in caplog.text
    assert _count_mcp_servers(manager) == 1
    assert calls == ["initialize", "tools/list", "tools/call", "tools/call"]
    assert len(clients) == 2 and all(client.is_closed for client in clients)
