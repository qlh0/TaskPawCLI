from __future__ import annotations

import asyncio
import json
import logging
import os
from contextlib import AsyncExitStack, asynccontextmanager
from enum import StrEnum

import anyio
import httpx
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import get_default_environment, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared.exceptions import McpError
from mcp.types import CONNECTION_CLOSED, JSONRPCMessage, PaginatedRequestParams
from pydantic import ValidationError

from taskpaw.mcp.config import McpServerSpec
from taskpaw.mcp.trust import effective_cwd


class ConnectionState(StrEnum):
    DISCONNECTED = "DISCONNECTED"
    CONNECTING = "CONNECTING"
    READY = "READY"
    RECONNECTING = "RECONNECTING"
    FAILED = "FAILED"
    NEEDS_RELOAD = "NEEDS_RELOAD"
    SKIPPED = "SKIPPED"
    CLOSED = "CLOSED"


class McpConnectionError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


class InvalidMcpResponse(ValueError):
    pass


class McpServerConnection:
    def __init__(self, spec: McpServerSpec, project_root: str):
        self.spec = spec
        self.project_root = project_root
        self.state = ConnectionState.DISCONNECTED
        self.last_error: McpConnectionError | None = None
        self._lock = asyncio.Lock()
        self._owner: asyncio.Task | None = None
        self._stop = asyncio.Event()
        self._session: ClientSession | None = None
        self._closing = False
        self._catalog: list | None = None
        self._fingerprint: str | None = None

    async def _own_session(self, ready: asyncio.Future) -> None:
        # AnyIO requires the same task to enter and exit the SDK cancel scopes.
        try:
            async with AsyncExitStack() as stack:
                self._session = await stack.enter_async_context(self._transport())
                tools = await self._discover_tools(self._session)
                ready.set_result(tools)
                await self._stop.wait()
        except Exception as exc:
            if self._stop.is_set() and ready.done() and not ready.cancelled():
                logging.getLogger(__name__).warning("MCP SDK reported an error during cleanup.")
            self.last_error = _connection_error(exc, startup=not ready.done())
            if not ready.done():
                ready.set_exception(self.last_error)
            elif not self._closing:
                self.state = ConnectionState.DISCONNECTED
        finally:
            self._session = None

    @staticmethod
    async def _discover_tools(session: ClientSession) -> list:
        tools = []
        cursor = None
        seen = set()
        while True:
            page = (
                await session.list_tools(params=PaginatedRequestParams(cursor=cursor))
                if cursor
                else await session.list_tools()
            )
            tools.extend(page.tools)
            cursor = page.nextCursor
            if not cursor:
                return tools
            if cursor in seen:
                raise InvalidMcpResponse("MCP tools/list returned a repeated cursor.")
            seen.add(cursor)

    async def _stop_owner(self, *, cancel: bool = False) -> None:
        if self._owner is None:
            return
        self._stop.set()
        if cancel and not self._owner.done():
            self._owner.cancel()
        await asyncio.shield(asyncio.gather(self._owner, return_exceptions=True))
        self._owner = None

    async def _open(self) -> list:
        self._stop = asyncio.Event()
        ready = asyncio.get_running_loop().create_future()
        self._owner = asyncio.create_task(self._own_session(ready))
        try:
            async with asyncio.timeout(self.spec.startup_timeout):
                return await asyncio.shield(ready)
        except (TimeoutError, asyncio.CancelledError):
            ready.cancel()
            # Cancel startup before exiting its SDK context.
            await self._stop_owner(cancel=True)
            raise
        except McpConnectionError:
            await self._stop_owner()
            raise

    async def _connect(self, *, recovering: bool) -> None:
        self.state = ConnectionState.RECONNECTING if recovering else ConnectionState.CONNECTING
        attempts = self.spec.reconnect_attempts if recovering else self.spec.reconnect_attempts + 1
        for attempt in range(attempts):
            if recovering or attempt:
                await asyncio.sleep(2 ** (attempt if recovering else attempt - 1))
            if self._closing:
                raise McpConnectionError("MCP_CLOSED", "MCP connection is closed.")
            try:
                tools = await self._open()
            except (McpConnectionError, TimeoutError) as exc:
                self.last_error = _connection_error(exc, startup=True)
                if self.last_error.code in {
                    "MCP_INVALID_RESPONSE",
                    "MCP_INVALID_CONFIG",
                    "MCP_PROTOCOL_ERROR",
                }:
                    break
                continue
            fingerprint = _catalog_fingerprint(tools)
            if self._fingerprint is not None and self._fingerprint != fingerprint:
                await self._stop_owner()
                self.state = ConnectionState.NEEDS_RELOAD
                self.last_error = McpConnectionError(
                    "MCP_NEEDS_RELOAD", "MCP tool catalog changed. Restart TaskPaw to reload it."
                )
                raise self.last_error
            self._catalog = tools
            self._fingerprint = fingerprint
            self.state = ConnectionState.READY
            self.last_error = None
            return
        self.state = ConnectionState.FAILED
        raise self.last_error or McpConnectionError(
            "MCP_CONNECTION_LOST", "MCP connection is unavailable."
        )

    async def catalog(self) -> list:
        async with self._lock:
            await self._ensure_ready()
            return list(self._catalog or [])

    async def _ensure_ready(self) -> None:
        if self._closing:
            raise McpConnectionError("MCP_CLOSED", "MCP connection is closed.")
        if self.state == ConnectionState.NEEDS_RELOAD and self.last_error:
            raise self.last_error
        if self.state != ConnectionState.READY or self._session is None:
            await self._stop_owner()
            await self._connect(recovering=self._fingerprint is not None)

    async def request(self, operation, *, tool_call: bool = False):
        async with self._lock:
            await self._ensure_ready()
            request = asyncio.create_task(operation(self._session))
            try:
                async with asyncio.timeout(self.spec.request_timeout):
                    done, _ = await asyncio.wait(
                        (request, self._owner), return_when=asyncio.FIRST_COMPLETED
                    )
                    if request in done:
                        return request.result()
                    raise self.last_error or McpConnectionError(
                        "MCP_CONNECTION_LOST", "MCP connection was lost."
                    )
            except asyncio.CancelledError:
                self.state = ConnectionState.DISCONNECTED
                raise
            except Exception as exc:
                failure = _connection_error(exc)
                if failure.code in {"MCP_REQUEST_TIMEOUT", "MCP_CONNECTION_LOST"}:
                    self.state = ConnectionState.DISCONNECTED
                    if tool_call:
                        code = (
                            failure.code
                            if failure.code == "MCP_REQUEST_TIMEOUT"
                            else "MCP_OUTCOME_UNKNOWN"
                        )
                        failure = McpConnectionError(
                            code, f"{failure} Remote tool outcome is unknown."
                        )
                self.last_error = failure
                raise failure from None
            finally:
                request.cancel()
                await asyncio.gather(request, return_exceptions=True)
                if self.state == ConnectionState.DISCONNECTED:
                    # The owner cleans up while the failed call returns. Close and the
                    # next connection attempt still wait for that cleanup to finish.
                    self._stop.set()

    async def close(self) -> None:
        self._closing = True
        async with self._lock:
            try:
                await self._stop_owner()
            finally:
                self.state = ConnectionState.CLOSED

    @asynccontextmanager
    async def _transport(self):
        spec = self.spec
        if spec.type in {"stdio", "local"}:
            if not spec.command:
                raise McpConnectionError("MCP_INVALID_CONFIG", "MCP server is missing command.")
            params = StdioServerParameters(
                command=spec.command,
                args=spec.args,
                env=_stdio_environment(spec.env),
                cwd=effective_cwd(spec, self.project_root),
            )
            with open(os.devnull, "w", encoding="utf-8") as errlog:
                async with (
                    stdio_client(params, errlog=errlog) as (read, write),
                    ClientSession(read, write) as session,
                ):
                    await session.initialize()
                    yield session
            return
        if spec.type in {"http", "streamable_http", "streamable-http"}:
            if not spec.url:
                raise McpConnectionError("MCP_INVALID_CONFIG", "MCP server is missing URL.")
            async with (
                httpx.AsyncClient(
                    headers=spec.headers or None,
                    timeout=httpx.Timeout(spec.request_timeout),
                    event_hooks={"response": [_validate_http_response]},
                ) as http_client,
                streamable_http_client(
                    spec.url,
                    http_client=http_client,
                ) as (read, write, _session_id),
                ClientSession(read, write) as session,
            ):
                await session.initialize()
                yield session
            return
        raise McpConnectionError("MCP_INVALID_CONFIG", "Unsupported MCP transport.")


def _stdio_environment(explicit: dict[str, str]) -> dict[str, str]:
    keys = {"WINDIR", "COMSPEC", "TMP"} if os.name == "nt" else {"TMPDIR", "LANG"}
    inherited = get_default_environment()
    inherited.update(
        (key, value)
        for key, value in os.environ.items()
        if (key in keys or (os.name != "nt" and key.startswith("LC_")))
        and not value.startswith("()")
    )
    return {**inherited, **explicit}


def _catalog_fingerprint(tools: list) -> str:
    definitions = [
        (
            tool.name,
            tool.inputSchema,
            tool.annotations.model_dump(mode="json") if tool.annotations else None,
        )
        for tool in tools
    ]
    return json.dumps(sorted(definitions, key=lambda tool: tool[0]), sort_keys=True)


def _connection_error(exc: BaseException, *, startup: bool = False) -> McpConnectionError:
    if isinstance(exc, McpConnectionError):
        return exc
    if isinstance(exc, BaseExceptionGroup):
        errors = [_connection_error(child, startup=startup) for child in exc.exceptions]
        return next((error for error in errors if error.code == "MCP_INVALID_RESPONSE"), errors[0])
    if isinstance(exc, InvalidMcpResponse):
        return McpConnectionError("MCP_INVALID_RESPONSE", str(exc))
    if isinstance(exc, (TimeoutError, httpx.TimeoutException)):
        code = "MCP_STARTUP_TIMEOUT" if startup else "MCP_REQUEST_TIMEOUT"
        return McpConnectionError(
            code, "MCP startup timed out." if startup else "MCP request timed out."
        )
    if isinstance(
        exc,
        (
            OSError,
            EOFError,
            httpx.TransportError,
            anyio.ClosedResourceError,
            anyio.BrokenResourceError,
            anyio.EndOfStream,
        ),
    ) or (
        isinstance(exc, McpError)
        and (exc.error.code, exc.error.message)
        in {
            (CONNECTION_CLOSED, "Connection closed"),
            (32600, "Session terminated"),  # SDK response for an expired HTTP session (404).
        }
    ):
        return McpConnectionError("MCP_CONNECTION_LOST", "MCP connection was lost.")
    if isinstance(exc, (McpError, ValidationError, ValueError)):
        return McpConnectionError("MCP_PROTOCOL_ERROR", "MCP request or response was invalid.")
    return McpConnectionError(
        "MCP_STARTUP_FAILED" if startup else "MCP_CONNECTION_LOST",
        "MCP startup failed." if startup else "MCP connection was lost.",
    )


async def _validate_http_response(response: httpx.Response) -> None:
    """Reject non-MCP JSON before the SDK logs a traceback with the raw payload."""
    if response.request.method != "POST" or not response.is_success:
        return
    if not response.headers.get("content-type", "").lower().startswith("application/json"):
        return
    content = await response.aread()
    # Notifications commonly return an empty 202 response.
    if not content and response.status_code in {202, 204}:
        return
    try:
        JSONRPCMessage.model_validate_json(content)
    except ValidationError:
        detail = ""
        try:
            payload = json.loads(content)
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("code"), int):
            detail = f" (service code {payload['code']})"
        raise InvalidMcpResponse(
            f"Server returned invalid MCP JSON-RPC{detail}; check the MCP URL and credentials."
        ) from None
