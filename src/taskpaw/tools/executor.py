from __future__ import annotations

import asyncio
import json
import logging
from contextlib import nullcontext
from copy import deepcopy
from inspect import isawaitable
from typing import Any

from taskpaw.policy import AuditLog
from taskpaw.tools.base import Tool, ToolContext, ToolDecision, ToolInputError, ToolResult
from taskpaw.tools.registry import ToolRegistry


class ToolExecutor:
    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    async def execute_all(
        self,
        calls: list[dict[str, Any]],
        context: ToolContext,
    ) -> list[ToolResult]:
        read_calls: list[tuple[dict[str, Any], Tool]] = []
        sequential_calls: list[tuple[dict[str, Any], Tool | None]] = []

        for call in calls:
            name = _tool_call_name(call)
            tool = self.registry.get(name)
            if tool and tool.is_read_only and tool.is_concurrency_safe:
                read_calls.append((call, tool))
            else:
                sequential_calls.append((call, tool))

        participants = [tool for _, tool in (*read_calls, *sequential_calls) if tool]
        if any(
            source.external_source
            and any(
                index != other_index and other.sensitive
                for other_index, other in enumerate(participants)
            )
            for index, source in enumerate(participants)
        ):
            context.security.mark_external()

        results: list[ToolResult] = []
        if read_calls:
            semaphore = asyncio.Semaphore(context.config.tools.max_concurrent_read)

            async def run_read(call: dict[str, Any], tool: Tool) -> ToolResult:
                async with semaphore:
                    return await self._execute_single(call, tool, context)

            results.extend(
                await asyncio.gather(*(run_read(call, tool) for call, tool in read_calls))
            )

        for call, tool in sequential_calls:
            results.append(await self._execute_single(call, tool, context))

        return results

    async def _execute_single(
        self,
        call: dict[str, Any],
        tool: Tool | None,
        context: ToolContext,
    ) -> ToolResult:
        tool_call_id = str(call.get("id") or "")
        name = _tool_call_name(call)
        if not tool:
            return ToolResult(
                tool_use_id=tool_call_id,
                content=(
                    f'Tool "{name}" not found. Available tools: '
                    f"{', '.join(self.registry.list_names())}"
                ),
                is_error=True,
                error_code="INVALID_INPUT",
            )

        if tool.mcp_server_name is not None:
            return await self._execute_mcp(call, tool, context)

        payload = _tool_call_arguments(call)
        audit = AuditLog(context.config.policy.audit_log_path)
        approver = "none"
        try:
            data = tool.validate(payload)
            decision = await self._approval_decision(tool, data, context)
            if decision in {"deny", "skip"}:
                approver = "hitl"
                audit.record(
                    tool_name=tool.name,
                    input_data=data,
                    outcome=decision,
                    approver=approver,
                    cwd=context.cwd,
                )
                return ToolResult(
                    tool_use_id=tool_call_id,
                    content=f'Tool "{tool.name}" was {decision}ed by approval policy.',
                    is_error=True,
                    error_code="APPROVAL_REQUIRED",
                )
            if tool.requires_approval or context.config.policy.hitl_mode == "always":
                approver = "hitl"

            result = await tool.execute(data, context)
            result.tool_use_id = tool_call_id
            if not tool.is_read_only and context.config.features.audit_log:
                audit.record(
                    tool_name=tool.name,
                    input_data=data,
                    outcome="allow" if not result.is_error else "error",
                    approver=approver,
                    cwd=context.cwd,
                )
            return result
        except ToolInputError as exc:
            return ToolResult(
                str(exc),
                is_error=True,
                tool_use_id=tool_call_id,
                error_code="INVALID_INPUT",
                source=tool.name,
            )
        except Exception as exc:  # noqa: BLE001 - tool errors must flow back to the model
            if context.config.features.audit_log and tool and not tool.is_read_only:
                audit.record(
                    tool_name=tool.name,
                    input_data=payload,
                    outcome="error",
                    approver=approver,
                    cwd=context.cwd,
                )
            return ToolResult(
                tool_use_id=tool_call_id,
                content=f'Tool "{name}" execution error: {exc}',
                is_error=True,
            )

    async def _execute_mcp(
        self,
        call: dict[str, Any],
        tool: Tool,
        context: ToolContext,
    ) -> ToolResult:
        payload: dict[str, Any] = {}
        reasons: list[str] = []
        approver = "none"
        outcome = "error"
        result = ToolResult(
            "MCP tool execution failed.", is_error=True, error_code="MCP_TOOL_ERROR"
        )
        try:
            payload = _mcp_arguments(call)
            data = tool.validate(payload)
            async with tool.mcp_approval_lock or nullcontext():
                permission = tool.mcp_permission
                if permission == "deny":
                    reasons.append("local_deny")
                    outcome = "deny"
                    result = ToolResult(
                        "Local permissions deny this MCP tool.",
                        is_error=True,
                        error_code="MCP_DENIED",
                    )
                    return result
                policy = context.task_policy
                expansion = policy is not None and not policy.permits(tool.name, data)
                if expansion:
                    reasons.append("task_policy_expansion")
                if permission != "allow":
                    reasons.append("local_ask")
                if context.config.policy.hitl_mode == "always":
                    reasons.append("global_hitl")
                if tool.sensitive and context.security.has_external_content:
                    reasons.append("external_content")
                if reasons:
                    decision = "deny"
                    if context.approval_callback is not None:
                        approver = "hitl"
                        try:
                            reply = context.approval_callback(
                                {
                                    "tool_name": tool.name,
                                    "input": AuditLog.redact(data),
                                    "danger_level": tool.danger_level,
                                    "description": tool.description,
                                    "security_required": True,
                                    "approval_reasons": list(reasons),
                                    "mcp_server_name": tool.mcp_server_name,
                                    "mcp_remote_tool_name": tool.mcp_remote_tool_name,
                                }
                            )
                            decision = await reply if isawaitable(reply) else reply
                        except Exception:
                            reasons.append("approval_error")
                    if decision != "approve":
                        outcome = "skip" if decision == "skip" else "deny"
                        result = ToolResult(
                            "Explicit approval is required for this MCP tool.",
                            is_error=True,
                            error_code="APPROVAL_REQUIRED",
                        )
                        return result
                    if expansion and policy is not None:
                        policy.extend(tool.name, data)
            result = await tool.execute(data, context, sensitive_approved=bool(reasons))
            if result.is_error and result.error_code is None:
                result.error_code = "MCP_TOOL_ERROR"
            outcome = "error" if result.is_error else "allow"
            return result
        except ToolInputError:
            result = ToolResult(
                "Invalid MCP tool input.", is_error=True, error_code="INVALID_INPUT"
            )
            return result
        except asyncio.CancelledError:
            outcome = "skip"
            result.error_code = "MCP_CANCELLED"
            raise
        except Exception:
            return result
        finally:
            result.tool_use_id = str(call.get("id") or "")
            result.source = tool.name
            if context.config.features.audit_log:
                try:
                    AuditLog(context.config.policy.audit_log_path).record(
                        tool_name=tool.name,
                        input_data=payload,
                        outcome=outcome,
                        approver=approver,
                        cwd=context.cwd,
                        mcp_server_name=tool.mcp_server_name,
                        mcp_remote_tool_name=tool.mcp_remote_tool_name,
                        permission_source=tool.mcp_permission_source,
                        approval_reasons=reasons,
                        error_code=result.error_code,
                    )
                except (OSError, ValueError):
                    logging.getLogger(__name__).warning("Could not write MCP tool audit event.")

    async def _approval_decision(
        self,
        tool: Tool,
        payload: dict[str, Any],
        context: ToolContext,
    ) -> ToolDecision:
        mode = context.config.policy.hitl_mode
        if tool.sensitive and context.security.has_external_content:
            return "approve"  # Tool.execute or the memory write handler requests explicit approval.
        if mode == "never":
            return "approve"
        if mode == "auto" and not tool.requires_approval:
            return "approve"
        if not context.approval_callback:
            return "deny"
        result = context.approval_callback(
            {
                "tool_name": tool.name,
                "input": deepcopy(payload),
                "danger_level": tool.danger_level,
                "description": tool.description,
            }
        )
        if asyncio.iscoroutine(result):
            result = await result
        return result


def _mcp_arguments(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    arguments = function.get("arguments", call.get("arguments", {}))
    try:
        arguments = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
        if isinstance(arguments, dict):
            return json.loads(json.dumps(arguments, allow_nan=False))
    except (TypeError, ValueError, RecursionError):
        pass
    raise ToolInputError("MCP tool input must be a JSON object.")


def _tool_call_name(call: dict[str, Any]) -> str:
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    return str(function.get("name") or call.get("name") or "")


def _tool_call_arguments(call: dict[str, Any]) -> dict[str, Any]:
    function = call.get("function") if isinstance(call.get("function"), dict) else {}
    arguments = function.get("arguments", call.get("arguments", {}))
    if isinstance(arguments, str):
        import json

        try:
            parsed = json.loads(arguments or "{}")
        except json.JSONDecodeError:
            parsed = {"raw": arguments}
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    return arguments if isinstance(arguments, dict) else {}
