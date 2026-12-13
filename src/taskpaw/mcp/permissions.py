from __future__ import annotations

from pathlib import Path

from taskpaw.mcp.config import _read_json

_RULES = ("allow", "ask", "deny")


class McpPermissionStore:
    def __init__(self):
        path = Path.home() / ".taskpaw" / "mcp-permissions.json"
        data = _read_json(path) or {}
        servers = data.get("servers")
        self._servers = (
            servers
            if type(data.get("version")) is int
            and data["version"] == 1
            and isinstance(servers, dict)
            else {}
        )

    def rule(self, server: str, tool: str) -> tuple[str, str]:
        config = self._servers.get(server, {})
        if not isinstance(config, dict):
            return "ask", "default"
        tools = config.get("tools", {})
        if not isinstance(tools, dict):
            return "ask", "default"
        if tool in tools:
            value = tools[tool]
            return (value, "tool") if value in _RULES else ("ask", "default")
        value = config.get("default")
        return (value, "server") if value in _RULES else ("ask", "default")
