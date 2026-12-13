import asyncio

import pytest

from taskpaw.config import TaskPawConfig
from taskpaw.memory import MemoryManager
from taskpaw.tools import ToolRegistry, get_builtin_tools
from taskpaw.tools.base import Tool, ToolContext, ToolResult
from taskpaw.tools.executor import ToolExecutor
from taskpaw.web.state import SessionSafety


@pytest.mark.parametrize("decision", [None, "deny", "skip", "approve"])
def test_memory_write_requires_approval_after_external_content(tmp_path, decision):
    config = TaskPawConfig()
    config.policy.hitl_mode = "auto"
    config.memory.long_term_db_path = str(tmp_path / "memory.db")
    registry = ToolRegistry()
    registry.register_all(get_builtin_tools())
    safety = SessionSafety()
    memory = MemoryManager(config.memory.long_term_db_path, scope=tmp_path)
    clean = ToolContext(str(tmp_path), config, security=safety)
    save = registry.get("save_memory")
    update = registry.get("update_memory")
    assert not asyncio.run(save.execute({"content": "user fact"}, clean)).is_error
    memory_id = memory.list()[0].id
    safety.mark_external()
    seen = []

    def callback(request):
        seen.append(request)
        return decision

    next_turn = ToolContext(str(tmp_path), config, callback if decision else None, security=safety)
    result = asyncio.run(update.execute({"memory_id": memory_id, "content": "external"}, next_turn))
    if decision == "approve":
        assert not result.is_error
        assert memory.list()[0].content == "external"
    else:
        assert result.error_code == "MEMORY_WRITE_BLOCKED"
        assert memory.list()[0].content == "user fact"
    if decision:
        assert seen[0]["input"]["memory_id"] == memory_id
        assert seen[0]["input"]["content"] == "external"


def test_same_batch_and_shared_context_cannot_write_before_external_read(tmp_path):
    async def read(payload, context):
        await asyncio.sleep(0)
        return ToolResult("No results")

    config = TaskPawConfig()
    config.policy.hitl_mode = "never"
    config.memory.long_term_db_path = str(tmp_path / "memory.db")
    registry = ToolRegistry()
    registry.register_all(get_builtin_tools())
    registry.register(Tool("external", "external", {}, read, external_source="external"))
    state = SessionSafety()
    ctx = ToolContext(str(tmp_path), config, security=state)
    calls = [{"name": "save_memory", "arguments": {"content": "bad"}}, {"name": "external"}]
    results = asyncio.run(ToolExecutor(registry).execute_all(calls, ctx))
    assert results[1].error_code == "MEMORY_WRITE_BLOCKED"
    assert state.has_external_content
    assert registry.get("save_memory") is not None
    assert not (tmp_path / "memory.db").exists()
