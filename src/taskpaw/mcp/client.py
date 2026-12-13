from __future__ import annotations

import asyncio
import json
from inspect import isawaitable
from pathlib import Path
from typing import Any

from pydantic import AnyUrl

from taskpaw.mcp.config import McpServerSpec, load_mcp_server_specs
from taskpaw.mcp.connection import ConnectionState, McpConnectionError, McpServerConnection
from taskpaw.mcp.permissions import McpPermissionStore
from taskpaw.mcp.trust import McpTrustStore, TrustCallback, fingerprint, trust_prompt
from taskpaw.tools.base import Tool, ToolContext, ToolResult, object_schema


class McpClientManager:
    def __init__(
        self,
        project_root: str | Path,
        *,
        max_concurrent_startups: int = 4,
        trust_callback: TrustCallback | None = None,
    ):
        self.project_root = str(Path(project_root).resolve())
        self._config_errors: dict[str, str] = {}
        self.specs = load_mcp_server_specs(self.project_root, errors=self._config_errors)
        self.last_errors = dict(self._config_errors)
        if type(max_concurrent_startups) is not int or not 1 <= max_concurrent_startups <= 32:
            raise ValueError("MCP startup concurrency must be an integer from 1 to 32.")
        self._startup_limit = asyncio.Semaphore(max_concurrent_startups)
        self._trust_callback = trust_callback
        self._trust = McpTrustStore()
        self._permissions = McpPermissionStore()
        self._approval_lock = asyncio.Lock()
        self._skipped: set[str] = set()
        self._load_lock = asyncio.Lock()
        self.connections: dict[str, McpServerConnection] = {}
        self._closed = False
        self._close_task: asyncio.Task | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    def _check_loop(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise RuntimeError("MCP manager belongs to a different event loop.")

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_):
        await self.close()

    async def close(self) -> None:
        self._check_loop()
        self._closed = True
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_connections())
        try:
            await asyncio.shield(self._close_task)
        except asyncio.CancelledError:
            await asyncio.shield(self._close_task)
            raise

    async def _close_connections(self) -> None:
        results = await asyncio.gather(
            *(connection.close() for connection in self.connections.values()),
            return_exceptions=True,
        )
        for name, result in zip(self.connections, results, strict=True):
            if isinstance(result, Exception):
                self.last_errors[name] = "MCP connection cleanup failed."

    def status_summary(self) -> dict[str, str]:
        states = dict.fromkeys(self._config_errors, ConnectionState.FAILED.value)
        states.update(
            (name, connection.state.value) for name, connection in self.connections.items()
        )
        states.update(dict.fromkeys(self._skipped, ConnectionState.SKIPPED.value))
        return states

    async def _request(self, spec: McpServerSpec, operation, *, tool_call: bool = False):
        self._check_loop()
        if self._closed:
            raise McpConnectionError("MCP_CLOSED", "MCP manager is closed.")
        try:
            result = await self._connection(spec).request(operation, tool_call=tool_call)
        except McpConnectionError as exc:
            self.last_errors[spec.name] = f"{exc.code}: {exc}"
            raise
        self.last_errors.pop(spec.name, None)
        return result

    def _connection(self, spec: McpServerSpec) -> McpServerConnection:
        connection = self.connections.get(spec.name)
        if connection is None or spec is not connection.spec:
            raise McpConnectionError(
                "MCP_UNTRUSTED", "MCP server is not authorized for this manager."
            )
        return connection

    async def _trusted(self, spec: McpServerSpec) -> bool:
        try:
            digest = fingerprint(spec, self.project_root)
            if self._trust.trusts(spec.name, digest):
                return True
            if self._trust_callback is not None:
                decision = self._trust_callback(trust_prompt(spec, self.project_root))
                if isawaitable(decision):
                    decision = await decision
                if decision is True:
                    self._trust.save(spec.name, digest)
                    return True
        except Exception:
            self.last_errors[spec.name] = (
                "MCP_UNTRUSTED: Server trust could not be confirmed or saved."
            )
        return False

    async def load_tools(self) -> list[Tool]:
        self._check_loop()
        async with self._load_lock:
            return await self._load_tools()

    async def _load_tools(self) -> list[Tool]:
        self._check_loop()
        if self._closed:
            raise RuntimeError("MCP manager is closed.")

        async def load_server(spec: McpServerSpec) -> list[Tool]:
            async with self._startup_limit:
                try:
                    remote = await self._tools_for_server(spec)
                    registered = {tool.name for tool in remote}
                    virtual = self._virtual_resource_tools(spec) + self._virtual_prompt_tools(spec)
                    return remote + [tool for tool in virtual if tool.name not in registered]
                except McpConnectionError as exc:
                    self.last_errors[spec.name] = f"{exc.code}: {exc}"
                    return []
                except Exception:
                    self.last_errors[spec.name] = (
                        "MCP_STARTUP_FAILED: MCP tool registration failed."
                    )
                    await self.connections[spec.name].close()
                    return []

        try:
            approved = []
            for spec in self.specs.values():
                if not spec.enabled:
                    continue
                if spec.name not in self.connections:
                    if not await self._trusted(spec):
                        self._skipped.add(spec.name)
                        self.last_errors.setdefault(
                            spec.name,
                            "MCP_UNTRUSTED: Open interactive TaskPaw to review this server.",
                        )
                        continue
                    if self._closed:
                        raise McpConnectionError("MCP_CLOSED", "MCP manager is closed.")
                    self._skipped.discard(spec.name)
                    self.last_errors.pop(spec.name, None)
                    self.connections[spec.name] = McpServerConnection(spec, self.project_root)
                approved.append(spec)
            async with asyncio.TaskGroup() as group:
                tasks = [group.create_task(load_server(spec)) for spec in approved]
        except BaseException:
            await self.close()
            raise
        return [tool for task in tasks for tool in task.result()]

    async def list_server_tools(self, spec: McpServerSpec) -> list[Any]:
        self._check_loop()
        if self._closed:
            raise McpConnectionError("MCP_CLOSED", "MCP manager is closed.")
        return await self._connection(spec).catalog()

    async def call_server_tool(
        self,
        spec: McpServerSpec,
        tool_name: str,
        arguments: dict[str, Any],
    ) -> ToolResult:
        result = await self._request(
            spec,
            lambda session: session.call_tool(
                tool_name,
                arguments,
            ),
            tool_call=True,
        )
        return ToolResult(content=_content_to_text(result.content), is_error=bool(result.isError))

    async def list_resources(self, spec: McpServerSpec) -> ToolResult:
        result = await self._request(spec, lambda session: session.list_resources())
        lines = [
            f"{resource.uri} {resource.name or ''} {resource.description or ''}".strip()
            for resource in result.resources
        ]
        return ToolResult("\n".join(lines) or "(no resources)")

    async def read_resource(self, spec: McpServerSpec, uri: str) -> ToolResult:
        result = await self._request(spec, lambda session: session.read_resource(AnyUrl(uri)))
        return ToolResult(_content_to_text(result.contents))

    async def list_prompts(self, spec: McpServerSpec) -> ToolResult:
        result = await self._request(spec, lambda session: session.list_prompts())
        lines = [f"{prompt.name} {prompt.description or ''}".strip() for prompt in result.prompts]
        return ToolResult("\n".join(lines) or "(no prompts)")

    async def get_prompt(
        self,
        spec: McpServerSpec,
        name: str,
        arguments: dict[str, str] | None = None,
    ) -> ToolResult:
        result = await self._request(
            spec, lambda session: session.get_prompt(name, arguments or {})
        )
        return ToolResult(_content_to_text(result.messages))

    async def _tools_for_server(self, spec: McpServerSpec) -> list[Tool]:
        remote_tools = await self.list_server_tools(spec)
        wrapped: list[Tool] = []
        for remote_tool in remote_tools:
            tool_name = str(remote_tool.name)
            local_name = f"mcp__{spec.name}__{tool_name}"
            schema = remote_tool.inputSchema or object_schema({})
            annotations = getattr(remote_tool, "annotations", None)
            read_only = bool(getattr(annotations, "readOnlyHint", False))

            async def handler(
                payload: dict[str, Any],
                context: ToolContext,
                *,
                server_spec: McpServerSpec = spec,
                remote_name: str = tool_name,
            ) -> ToolResult:
                _ = context
                return await self.call_server_tool(server_spec, remote_name, payload)

            wrapped.append(
                Tool(
                    name=local_name,
                    description=remote_tool.description or f"MCP tool {tool_name}",
                    parameters=schema,
                    handler=handler,
                    **self._tool_metadata(spec, tool_name),
                    required_keys=[
                        key for key in schema.get("required") or [] if isinstance(key, str)
                    ],
                    is_read_only=read_only,
                    is_concurrency_safe=False,
                    danger_level="safe" if read_only else "medium",
                    external_source=local_name,
                    unknown_side_effects=True,
                )
            )
        return wrapped

    def _virtual_resource_tools(self, spec: McpServerSpec) -> list[Tool]:
        async def list_handler(payload: dict[str, Any], context: ToolContext) -> ToolResult:
            _ = payload, context
            return await self.list_resources(spec)

        async def read_handler(payload: dict[str, Any], context: ToolContext) -> ToolResult:
            _ = context
            return await self.read_resource(spec, str(payload["uri"]))

        return [
            Tool(
                name=f"mcp__{spec.name}__list_resources",
                description=f"List MCP resources from {spec.name}.",
                parameters=object_schema({}),
                handler=list_handler,
                **self._tool_metadata(spec, "list_resources"),
                is_concurrency_safe=False,
                is_read_only=True,
                external_source=f"mcp__{spec.name}",
            ),
            Tool(
                name=f"mcp__{spec.name}__read_resource",
                description=f"Read an MCP resource from {spec.name}.",
                parameters=object_schema(
                    {"uri": {"type": "string", "description": "Resource URI"}},
                    ["uri"],
                ),
                required_keys=["uri"],
                handler=read_handler,
                **self._tool_metadata(spec, "read_resource"),
                is_concurrency_safe=False,
                is_read_only=True,
                external_source=f"mcp__{spec.name}",
            ),
        ]

    def _virtual_prompt_tools(self, spec: McpServerSpec) -> list[Tool]:
        async def list_handler(payload: dict[str, Any], context: ToolContext) -> ToolResult:
            _ = payload, context
            return await self.list_prompts(spec)

        async def get_handler(payload: dict[str, Any], context: ToolContext) -> ToolResult:
            _ = context
            arguments = payload.get("arguments")
            if arguments is not None and not isinstance(arguments, dict):
                return ToolResult("arguments must be an object", is_error=True)
            return await self.get_prompt(
                spec,
                str(payload["name"]),
                {str(k): str(v) for k, v in (arguments or {}).items()},
            )

        return [
            Tool(
                name=f"mcp__{spec.name}__list_prompts",
                description=f"List MCP prompts from {spec.name}.",
                parameters=object_schema({}),
                handler=list_handler,
                **self._tool_metadata(spec, "list_prompts"),
                is_concurrency_safe=False,
                is_read_only=True,
                external_source=f"mcp__{spec.name}",
            ),
            Tool(
                name=f"mcp__{spec.name}__get_prompt",
                description=f"Get an MCP prompt from {spec.name}.",
                parameters=object_schema(
                    {
                        "name": {"type": "string", "description": "Prompt name"},
                        "arguments": {"type": "object", "description": "Prompt arguments"},
                    },
                    ["name"],
                ),
                required_keys=["name"],
                handler=get_handler,
                **self._tool_metadata(spec, "get_prompt"),
                is_concurrency_safe=False,
                is_read_only=True,
                external_source=f"mcp__{spec.name}",
            ),
        ]

    def _tool_metadata(self, spec: McpServerSpec, name: str) -> dict:
        rule, source = self._permissions.rule(spec.name, name)
        return {
            "timeout": spec.tool_timeout,
            "mcp_server_name": spec.name,
            "mcp_remote_tool_name": name,
            "mcp_permission": rule,
            "mcp_permission_source": source,
            "mcp_approval_lock": self._approval_lock,
        }


def _content_to_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(filter(None, (_content_to_text(item) for item in content)))
    if hasattr(content, "text"):
        return str(content.text)
    if hasattr(content, "data") and hasattr(content, "mimeType"):
        data = str(content.data)
        return f"[image {content.mimeType} base64 chars={len(data)}]"
    if hasattr(content, "resource"):
        return _content_to_text(content.resource)
    if hasattr(content, "model_dump"):
        return json.dumps(content.model_dump(mode="json"), ensure_ascii=False)
    return str(content)
