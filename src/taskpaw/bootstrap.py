from __future__ import annotations

from contextlib import asynccontextmanager

from taskpaw.config import TaskPawConfig
from taskpaw.mcp import McpClientManager
from taskpaw.mcp.trust import TrustCallback
from taskpaw.tools import ToolRegistry, get_builtin_tools


@asynccontextmanager
async def build_tool_registry(
    *,
    config: TaskPawConfig,
    cwd: str,
    trust_callback: TrustCallback | None = None,
):
    registry = ToolRegistry()
    registry.register_all(get_builtin_tools())
    if not config.features.mcp:
        yield registry, None
        return
    async with McpClientManager(
        cwd,
        max_concurrent_startups=config.mcp.max_concurrent_startups,
        trust_callback=trust_callback,
    ) as manager:
        registry.register_all(await manager.load_tools())
        yield registry, manager
