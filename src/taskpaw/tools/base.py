from __future__ import annotations

import asyncio
import json
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from inspect import isawaitable
from typing import TYPE_CHECKING, Any, Literal

from taskpaw.config import TaskPawConfig
from taskpaw.web.state import SessionSafety, WebTask

if TYPE_CHECKING:
    from taskpaw.policy.task_policy import TaskPolicy


DangerLevel = Literal["safe", "medium", "high"]
ToolDecision = Literal["approve", "deny", "skip"]


class ToolInputError(ValueError):
    pass


@dataclass(slots=True)
class ToolResult:
    content: str
    is_error: bool = False
    display_summary: str | None = None
    tool_use_id: str | None = None
    error_code: str | None = None
    source: str | None = None
    trust_level: str = "untrusted"
    contains_external_content: bool = False
    source_ids: tuple[str, ...] = ()
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ToolContext:
    cwd: str
    config: TaskPawConfig
    approval_callback: Callable[[dict[str, Any]], Awaitable[ToolDecision] | ToolDecision] | None = (
        None
    )
    skill_context_buffer: Any | None = None
    security: SessionSafety = field(default_factory=SessionSafety)
    web_task: WebTask | None = None
    task_policy: TaskPolicy | None = None

    async def approve_sensitive(
        self,
        name: str,
        payload: dict[str, Any],
        description: str,
        danger: str,
    ) -> bool:
        callback = self.approval_callback
        if callback is None or self.config.policy.hitl_mode == "never":
            return False
        # Give the callback its own copy. Its decision applies to this invocation only.
        decision = callback(
            {
                "tool_name": name,
                "input": json.loads(json.dumps(payload, sort_keys=True, allow_nan=False)),
                "danger_level": danger,
                "description": description,
                "security_required": True,
            }
        )
        if isawaitable(decision):
            decision = await decision
        return decision == "approve"


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], ToolContext], Awaitable[ToolResult]]
    is_read_only: bool = True
    is_concurrency_safe: bool = True
    danger_level: DangerLevel = "safe"
    requires_approval: bool = False
    timeout: float = 60.0
    required_keys: list[str] = field(default_factory=list)
    external_source: str | None = None
    unknown_side_effects: bool = False
    memory_write: bool = False
    mcp_server_name: str | None = None
    mcp_remote_tool_name: str | None = None
    mcp_permission: str = "ask"
    mcp_permission_source: str = "default"
    mcp_approval_lock: asyncio.Lock | None = None

    @property
    def sensitive(self) -> bool:
        return not self.is_read_only or self.unknown_side_effects or self.memory_write

    def definition(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

    def validate(self, payload: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(payload, dict):
            raise ToolInputError(f'tool "{self.name}" input must be an object')
        for key in self.required_keys:
            if key not in payload:
                raise ToolInputError(f'tool "{self.name}" missing required input: {key}')
        return payload

    async def execute(
        self, payload: dict[str, Any], context: ToolContext, *, sensitive_approved: bool = False
    ) -> ToolResult:
        try:
            data = self.validate(payload)
        except ToolInputError as exc:
            return ToolResult(str(exc), is_error=True, error_code="INVALID_INPUT", source=self.name)
        if (
            self.sensitive and context.security.has_external_content and not self.memory_write
            and not (self.mcp_server_name and sensitive_approved)
        ):
            data = json.loads(json.dumps(data, allow_nan=False))
            if not await context.approve_sensitive(
                self.name, data, self.description, self.danger_level
            ):
                return ToolResult(
                    "Explicit approval is required for this operation.",
                    is_error=True,
                    error_code="APPROVAL_REQUIRED",
                )
        if self.external_source:
            context.security.mark_external()
        try:
            async with asyncio.timeout(self.timeout):
                result = await self.handler(data, context)
        except TimeoutError:
            if not self.external_source:
                raise
            if self.mcp_server_name:
                result = ToolResult(
                    "MCP tool execution timed out. If sent, the remote outcome is unknown.",
                    is_error=True,
                    error_code="MCP_TOOL_TIMEOUT",
                )
            else:
                result = ToolResult(
                    "External tool execution timed out.", is_error=True, error_code="TIMEOUT"
                )
        except Exception as exc:
            from taskpaw.mcp.connection import McpConnectionError

            if isinstance(exc, McpConnectionError):
                result = ToolResult(str(exc), is_error=True, error_code=exc.code)
            elif not self.external_source:
                raise
            else:
                result = ToolResult(
                    "External tool execution failed.",
                    is_error=True,
                    error_code="EXTERNAL_TOOL_ERROR",
                )
        result.source = self.external_source or self.name
        result.trust_level = "untrusted"
        result.contains_external_content = bool(self.external_source)
        return result


def object_schema(
    properties: dict[str, dict[str, Any]],
    required: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": properties,
        "required": required or [],
    }
