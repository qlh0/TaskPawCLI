from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace

import anyio
import pytest
from mcp.shared.exceptions import McpError
from mcp.types import INVALID_PARAMS, ErrorData
from mcp.types import Tool as RemoteTool

from taskpaw.config import TaskPawConfig
from taskpaw.mcp.client import McpClientManager
from taskpaw.mcp.connection import McpConnectionError, McpServerConnection
from taskpaw.mcp.permissions import McpPermissionStore
from taskpaw.policy import AuditLog
from taskpaw.policy.task_policy import TaskPolicy, initialize_task_policy
from taskpaw.tools.base import Tool, ToolContext, ToolResult, object_schema
from taskpaw.tools.executor import ToolExecutor
from taskpaw.tools.registry import ToolRegistry
from taskpaw.web.state import SessionSafety


@pytest.fixture
def local_project(tmp_path, monkeypatch):
    home = tmp_path / "home"
    project = tmp_path / "project"
    for key in ("HOME", "USERPROFILE"):
        monkeypatch.setenv(key, str(home))
    (project / ".taskpaw").mkdir(parents=True)
    (home / ".taskpaw").mkdir(parents=True)
    return project


def _configure(project, servers):
    (project / ".taskpaw" / "mcp.json").write_text(
        json.dumps({"mcpServers": servers}), encoding="utf-8"
    )


class Session:
    def __init__(self, schema=None, operation=None):
        self.schema = schema or {"type": "object"}
        self.operation = operation

    async def list_tools(self):
        return SimpleNamespace(
            tools=[RemoteTool(name="echo", inputSchema=self.schema)], nextCursor=None
        )

    async def call_tool(self, *args, **kwargs):
        if self.operation:
            return await self.operation()
        return SimpleNamespace(content="echo", isError=False)


def test_startup_is_bounded_and_trust_finishes_before_transport(local_project, monkeypatch):
    names = [f"server{index}" for index in range(7)]
    _configure(
        local_project,
        {name: {"command": name, "trusted": True, "reconnect_attempts": 0} for name in names},
    )
    approvals = []
    active = 0
    peak = 0
    closed = []

    @asynccontextmanager
    async def transport(self):
        nonlocal active, peak
        assert approvals == names
        active += 1
        peak = max(active, peak)
        try:
            try:
                await asyncio.sleep(0.02)
                if self.spec.name == names[2]:
                    raise OSError("token=untrusted")
            finally:
                active -= 1
            yield Session()
        finally:
            closed.append(self.spec.name)

    def approve(request):
        approvals.append(request.name)
        return request.name != names[-1]

    monkeypatch.setattr(McpServerConnection, "_transport", transport)

    async def run():
        async with McpClientManager(local_project, trust_callback=approve) as manager:
            tools = await manager.load_tools()
            registered = [
                tool.mcp_server_name for tool in tools if tool.mcp_remote_tool_name == "echo"
            ]
            assert registered == [name for name in names[:-1] if name != names[2]]
            assert manager.status_summary()[names[2]] == "FAILED"
            assert manager.status_summary()[names[-1]] == "SKIPPED"
            assert "token" not in manager.last_errors[names[2]]
        assert active == 0

    asyncio.run(run())
    assert peak == 4
    assert sorted(closed) == names[:-1]


def test_untrusted_config_and_fingerprint_changes_fail_closed(local_project, monkeypatch):
    config = {
        "url": "https://user:fake-password@example.test/private?token=fake-token",
        "headers": {"Authorization": "fake-header"},
        "trusted": True,
    }
    _configure(local_project, {"sample": config})
    calls = []

    @asynccontextmanager
    async def transport(self):
        calls.append(self.spec.name)
        yield Session()

    monkeypatch.setattr(McpServerConnection, "_transport", transport)

    async def load(callback=None):
        async with McpClientManager(local_project, trust_callback=callback) as manager:
            tools = await manager.load_tools()
            if not tools:
                with pytest.raises(McpConnectionError, match="not authorized"):
                    await manager.list_server_tools(manager.specs["sample"])
            return tools

    def approve(prompt):
        assert prompt.target == "https://example.test"
        assert prompt.header_keys == ("Authorization",)
        assert "fake" not in repr(prompt)
        return True

    assert asyncio.run(load()) == []
    assert calls == []
    assert asyncio.run(load(approve))
    trust_path = Path.home() / ".taskpaw" / "mcp-trust.json"
    assert "fake" not in trust_path.read_text(encoding="utf-8")
    assert asyncio.run(load())
    config["headers"]["Authorization"] = "fake-replacement"
    _configure(local_project, {"sample": config})
    assert asyncio.run(load()) == []
    assert len(calls) == 2
    trust_path.write_bytes(b"\xffinvalid")
    assert asyncio.run(load()) == []


@pytest.mark.parametrize("cancel", [False, True])
def test_interrupted_startup_releases_partial_resources(local_project, monkeypatch, cancel):
    _configure(
        local_project,
        {
            "sample": {
                "command": "mock",
                "startup_timeout": 0.05 if not cancel else 10,
                "reconnect_attempts": 0,
            }
        },
    )

    async def run():
        entered = asyncio.Event()
        released = asyncio.Event()

        @asynccontextmanager
        async def transport(self):
            entered.set()
            try:
                await asyncio.Event().wait()
                yield Session()
            finally:
                released.set()

        monkeypatch.setattr(McpServerConnection, "_transport", transport)
        async with McpClientManager(local_project, trust_callback=lambda _: True) as manager:
            task = asyncio.create_task(manager.load_tools())
            await entered.wait()
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
            else:
                assert await task == []
                assert "MCP_STARTUP_TIMEOUT" in manager.last_errors["sample"]
            assert released.is_set()
        await manager.close()
        with pytest.raises(McpConnectionError, match="closed"):
            await manager.call_server_tool(manager.specs["sample"], "echo", {})

    asyncio.run(run())


@pytest.mark.parametrize("failure", ["disconnect", "timeout", "protocol", "business", "catalog"])
def test_request_failure_never_replays_and_recovers_as_applicable(
    local_project, monkeypatch, failure
):
    _configure(
        local_project,
        {
            "sample": {
                "command": "mock",
                "request_timeout": 0.05,
                "reconnect_attempts": 1,
            }
        },
    )
    invocations = 0
    sessions = 0
    cleaned = 0

    async def do_call():
        nonlocal invocations
        invocations += 1
        if invocations == 1:
            if failure in {"disconnect", "catalog"}:
                raise anyio.BrokenResourceError
            if failure == "timeout":
                await asyncio.Event().wait()
            if failure == "protocol":
                raise McpError(ErrorData(code=INVALID_PARAMS, message="private remote detail"))
            return SimpleNamespace(content="business error", isError=True)
        return SimpleNamespace(content="ok", isError=False)

    @asynccontextmanager
    async def transport(self):
        nonlocal sessions, cleaned
        sessions += 1
        schema = (
            {"type": "object", "required": ["changed"]}
            if (failure == "catalog" and sessions > 1)
            else None
        )
        try:
            yield Session(schema, do_call)
        finally:
            cleaned += 1

    monkeypatch.setattr(McpServerConnection, "_transport", transport)

    async def run():
        async with McpClientManager(local_project, trust_callback=lambda _: True) as manager:
            assert await manager.load_tools()
            spec = manager.specs["sample"]
            if failure == "business":
                assert (await manager.call_server_tool(spec, "echo", {})).is_error
            else:
                with pytest.raises(McpConnectionError) as err:
                    await manager.call_server_tool(spec, "echo", {})
                expected = {
                    "timeout": "MCP_REQUEST_TIMEOUT",
                    "protocol": "MCP_PROTOCOL_ERROR",
                }.get(failure, "MCP_OUTCOME_UNKNOWN")
                assert err.value.code == expected
                assert "private" not in str(err.value)
            assert invocations == 1
            if failure == "catalog":
                with pytest.raises(McpConnectionError) as err:
                    await manager.call_server_tool(spec, "echo", {})
                assert err.value.code == "MCP_NEEDS_RELOAD"
                assert invocations == 1
            else:
                assert (await manager.call_server_tool(spec, "echo", {})).content == "ok"
                assert invocations == 2

    asyncio.run(run())
    assert sessions == cleaned == (1 if failure in {"business", "protocol"} else 2)


def _policy_tools(handler, *, permission="ask", lock=None):
    registry = ToolRegistry()
    tool = Tool(
        name="mcp__sample__get",
        description="test tool",
        parameters=object_schema({"repo": {"type": "string"}}),
        required_keys=["repo"],
        handler=handler,
        is_read_only=True,
        unknown_side_effects=True,
        mcp_server_name="sample",
        mcp_remote_tool_name="get",
        mcp_permission=permission,
        mcp_approval_lock=lock,
    )
    registry.register(tool)
    return registry, tool


def test_permissions_and_single_redacted_audit_events(local_project):
    path = Path.home() / ".taskpaw" / "mcp-permissions.json"
    path.write_text(
        json.dumps(
            {
                "version": 1,
                "servers": {
                    "sample": {
                        "default": "allow",
                        "tools": {"get": "deny", "broken": "invalid"},
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    store = McpPermissionStore()
    assert store.rule("sample", "get") == ("deny", "tool")
    assert store.rule("sample", "other") == ("allow", "server")
    assert store.rule("sample", "broken") == ("ask", "default")
    assert store.rule("unknown", "other") == ("ask", "default")
    path.write_text("{", encoding="utf-8")
    assert McpPermissionStore().rule("sample", "other") == ("ask", "default")

    async def run():
        calls = []
        prompts = []

        async def handler(data, _):
            calls.append(data)
            return ToolResult("full untrusted output")

        async def approve(event):
            prompts.append(event)
            return "approve"

        registry, tool = _policy_tools(handler, lock=asyncio.Lock())
        config = TaskPawConfig()
        config.policy.hitl_mode = "never"
        config.policy.audit_log_path = str(local_project / "audit.jsonl")
        context = ToolContext(
            cwd=str(local_project),
            config=config,
            approval_callback=approve,
            security=SessionSafety(has_external_content=True),
            task_policy=TaskPolicy(set(), {}),
        )
        executor = ToolExecutor(registry)

        async def call(arguments):
            (result,) = await executor.execute_all(
                [{"name": tool.name, "arguments": arguments}], context
            )
            return result

        tool.mcp_permission = "deny"
        assert (await call({"repo": "one"})).error_code == "MCP_DENIED"
        assert not prompts and not calls and not context.task_policy.allowed_tools
        tool.mcp_permission = "ask"
        assert (await call("malformed")).error_code == "INVALID_INPUT"
        assert not (await call({"repo": "one", "api_token": "synthetic-secret"})).is_error
        assert len(prompts) == 1
        assert prompts[0]["approval_reasons"] == [
            "task_policy_expansion",
            "local_ask",
            "external_content",
        ]
        assert prompts[0]["input"]["api_token"] == "***"
        assert context.task_policy.permits(
            tool.name, {"repo": "one", "api_token": "synthetic-secret"}
        )
        assert not context.task_policy.permits(tool.name, {"repo": "one-private"})
        context.approval_callback = None
        assert (await call({"repo": "other"})).error_code == "APPROVAL_REQUIRED"
        assert not context.task_policy.permits(tool.name, {"repo": "other"})
        events = AuditLog(config.policy.audit_log_path).tail()
        assert [event["outcome"] for event in events] == ["deny", "error", "allow", "deny"]
        assert all(event["mcp_server_name"] == "sample" for event in events)
        assert events[2]["input"]["api_token"] == "***"
        contents = Path(config.policy.audit_log_path).read_text(encoding="utf-8")
        assert "synthetic-secret" not in contents and "full untrusted output" not in contents
        config.features.audit_log = False
        await call({"repo": "other"})
        assert AuditLog(config.policy.audit_log_path).tail() == events

    asyncio.run(run())


def test_task_policy_validates_only_original_targets_and_exact_expansion():
    async def handler(*_):
        return ToolResult("unused")

    registry, tool = _policy_tools(handler)

    class Llm:
        def __init__(self, text):
            self.text = text
            self.calls = 0

        async def chat(self, messages, tools, *, system_prompt):
            self.calls += 1
            assert tools == [] and len(messages) == 1
            assert json.loads(messages[0].content)["request"] == "Read Owner/Repo"
            yield {"type": "text_delta", "text": self.text}

    async def run():
        def proposal(key="repo", value="Owner/Repo"):
            return json.dumps(
                {
                    "allowed_tools": [tool.name],
                    "allowed_targets": {tool.name: {key: [value]}},
                }
            )

        llm = Llm(proposal())
        assert await initialize_task_policy(llm, ToolRegistry(), "Read Owner/Repo") is None
        assert llm.calls == 0
        policy = await initialize_task_policy(llm, registry, "Read Owner/Repo")
        assert policy.permits(tool.name, {"repo": "owner/repo"})
        assert not policy.permits(tool.name, {"repo": "owner/repo-private"})
        assert (
            await initialize_task_policy(Llm(proposal("typo")), registry, "Read Owner/Repo") is None
        )
        assert (
            await initialize_task_policy(
                Llm(proposal(value="guessed/repo")), registry, "Read Owner/Repo"
            )
            is None
        )
        assert await initialize_task_policy(Llm("not JSON"), registry, "Read Owner/Repo") is None
        policy.extend(tool.name, {"repo": "repo2", "branch": "one"})
        policy.extend(tool.name, {"repo": "repo3", "branch": "two"})
        assert policy.permits(tool.name, {"repo": "repo2", "branch": "one"})
        assert not policy.permits(tool.name, {"repo": "repo2", "branch": "two"})
        fresh = await initialize_task_policy(llm, registry, "Read Owner/Repo")
        assert fresh is not policy and not fresh.permits(
            tool.name, {"repo": "repo2", "branch": "one"}
        )

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["react", "plan", "team"])
def test_query_engine_builds_one_policy_for_each_task(local_project, monkeypatch, mode):
    from taskpaw.agent.query_engine import QueryEngine

    starts = []
    observed = []

    async def handler(*_):
        return ToolResult("unused")

    registry, tool = _policy_tools(handler)

    class Llm:
        model_name = "test-model"
        provider_name = "test"
        max_context_window = 32000
        price_profile = None

    async def initialize(llm, received_registry, request):
        assert received_registry is registry
        assert isinstance(llm, Llm)
        policy = TaskPolicy({tool.name}, {})
        starts.append((request, policy))
        return policy

    for module in ("agent", "plan_execute", "orchestrator"):
        monkeypatch.setattr(f"taskpaw.agent.{module}.initialize_task_policy", initialize)

    async def react(**kwargs):
        observed.append(kwargs["task_policy"])
        yield {"type": "text_delta", "text": "done"}

    monkeypatch.setattr("taskpaw.agent.agent._query", react)
    config = TaskPawConfig()
    config.llm.api_key = "test-key"
    config.plan.keep_history = False
    config.memory.long_term_enabled = False

    async def run():
        engine = QueryEngine(
            llm_client=Llm(), tool_registry=registry, config=config, cwd=str(local_project)
        )
        for request in ("first raw request", "second raw request"):
            if mode == "react":
                events = engine.ask(request)
            elif mode == "plan":
                events = engine.plan(request)
            else:
                events = engine.team(request)
            assert (await anext(events))["type"] == "text_delta"
            await events.aclose()

    asyncio.run(run())
    assert [item[0] for item in starts] == ["first raw request", "second raw request"]
    assert starts[0][1] is not starts[1][1]
    if mode == "react":
        assert observed == [item[1] for item in starts]


def test_manager_serializes_worker_approval_without_serializing_execution(local_project):
    async def run():
        approval_count = 0
        peak_approvals = 0
        entered = 0
        both_running = asyncio.Event()

        async def approve(_):
            nonlocal approval_count, peak_approvals
            approval_count += 1
            peak_approvals = max(peak_approvals, approval_count)
            await asyncio.sleep(0.01)
            approval_count -= 1
            return "approve"

        async def handler(*_):
            nonlocal entered
            entered += 1
            if entered == 2:
                both_running.set()
            await both_running.wait()
            return ToolResult("done")

        registry, tool = _policy_tools(handler, lock=asyncio.Lock())
        config = TaskPawConfig()
        config.features.audit_log = False
        config.policy.hitl_mode = "never"
        policy = TaskPolicy(set(), {})
        calls = [{"name": tool.name, "arguments": {"repo": "one"}}]

        async def worker():
            context = ToolContext(
                cwd=str(local_project), config=config, approval_callback=approve, task_policy=policy
            )
            return await ToolExecutor(registry).execute_all(calls, context)

        async with asyncio.timeout(2):
            results = await asyncio.gather(worker(), worker())
        assert all(not result[0].is_error for result in results)
        assert entered == 2 and peak_approvals == 1
        assert policy.permits(tool.name, {"repo": "one"})

    asyncio.run(run())


def test_real_stdio_child_exits_when_handshake_is_cancelled(local_project):
    import sys

    started, stopped = (local_project / name for name in ("started", "stopped"))
    server = local_project / "blocking_server.py"
    server.write_text(
        "import sys\n"
        "from pathlib import Path\n"
        "Path(sys.argv[1]).touch()\n"
        "for _ in sys.stdin:\n"
        "    pass\n"
        "Path(sys.argv[2]).touch()\n",
        encoding="utf-8",
    )
    _configure(
        local_project,
        {
            "sample": {
                "command": sys.executable,
                "args": list(map(str, (server, started, stopped))),
                "startup_timeout": 10,
                "reconnect_attempts": 0,
            }
        },
    )

    async def run():
        async with McpClientManager(local_project, trust_callback=lambda _: True) as manager:
            startup = asyncio.create_task(manager.load_tools())
            async with asyncio.timeout(5):
                while not started.exists():
                    await asyncio.sleep(0.01)
            startup.cancel()
            with pytest.raises(asyncio.CancelledError):
                await startup
            assert stopped.exists()
            assert manager.status_summary() == {"sample": "CLOSED"}

    asyncio.run(run())


@pytest.mark.parametrize(
    ("entry", "ending"),
    [
        ("repl", "exit"),
        ("repl", "eof"),
        ("repl", "interrupt"),
        ("repl", "error"),
        ("cli", "success"),
        ("cli", "error"),
        ("turn", "success"),
        ("turn", "error"),
        ("turn", "cancel"),
        ("worker", "success"),
        ("worker", "error"),
        ("worker", "cancel"),
    ],
)
def test_application_entry_releases_manager(local_project, monkeypatch, entry, ending):
    import typer

    from taskpaw.entrypoints import cli, repl
    from taskpaw.mcp.config import load_mcp_server_specs
    from taskpaw.mcp.trust import McpTrustStore, fingerprint
    from taskpaw.runtime import api
    from taskpaw.types import QueryResult

    opened = []
    closed = []
    config = TaskPawConfig()
    config.llm.api_key = "test-key"
    config.memory.long_term_enabled = False
    root = str(local_project)
    _configure(local_project, {"sample": {"command": "test"}})
    spec = load_mcp_server_specs(root)["sample"]
    McpTrustStore().save(spec.name, fingerprint(spec, root))

    @asynccontextmanager
    async def transport(self):
        opened.append(self.spec.name)
        try:
            yield Session()
        finally:
            closed.append(self.spec.name)

    def model(_):
        return SimpleNamespace(model_name="test", provider_name="test", max_context_window=1000)

    monkeypatch.setattr(McpServerConnection, "_transport", transport)
    for module in (cli, repl, api):
        monkeypatch.setattr(module, "create_llm_client", model)

    class PromptSession:
        def __init__(self, **_):
            pass

        async def prompt_async(self):
            if ending == "eof":
                raise EOFError
            if ending == "interrupt":
                raise KeyboardInterrupt
            if ending == "error":
                raise RuntimeError("mock entry failure")
            return "/exit"

    class CliEngine:
        def __init__(self, **_):
            pass

        async def ask_complete_async(self, _):
            if ending == "error":
                raise RuntimeError("mock entry failure")
            return QueryResult(text="ok", total_tokens=0, turns=0)

    async def engine_events(*_, **__):
        if ending == "error":
            yield {"type": "error", "error": RuntimeError("mock entry failure")}
        if ending == "cancel":
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
        yield {"type": "text_delta", "text": "ok"}

    monkeypatch.setattr(repl, "PromptSession", PromptSession)
    monkeypatch.setattr(cli, "QueryEngine", CliEngine)
    monkeypatch.setattr(api, "_engine_events", engine_events)

    async def run():
        if entry == "repl":
            operation = repl.start_repl(root, config)
        elif entry == "cli":
            operation = cli._run_prompt("prompt", root, config)
        else:
            server = api.RuntimeApiServer(cwd=root, config=config, api_key="test-runtime-key")
            if entry == "turn":
                operation = server._run_turn(server._create_thread(), "prompt")
            else:
                monkeypatch.setattr(server.task_manager, "is_canceled", lambda _: False)
                task = SimpleNamespace(id="test", attempts=1, mode="react", prompt="prompt")
                operation = server._run_task(task)
        if ending == "error":
            with pytest.raises(typer.Exit if entry == "cli" else RuntimeError):
                await operation
        elif ending == "cancel":
            with pytest.raises(asyncio.CancelledError):
                await asyncio.create_task(operation)
        else:
            await operation
        assert opened == closed == ["sample"]

    asyncio.run(run())


def test_trust_prompt_shows_command_and_filters_obvious_credentials(local_project, monkeypatch):
    from taskpaw.mcp.config import load_mcp_server_specs
    from taskpaw.mcp.trust import trust_prompt

    monkeypatch.setenv("TEST_MCP_CREDENTIAL", "fake-env")
    _configure(
        local_project,
        {
            "sample": {
                "command": "npx",
                "args": [
                    "-y",
                    "example-mcp",
                    "--token",
                    "fake-token",
                    "--password=fake-password",
                    "${TEST_MCP_CREDENTIAL}",
                    "--url=https://example.test/?key=fake-url-key",
                ],
            },
        },
    )
    spec = load_mcp_server_specs(local_project)["sample"]
    prompt = trust_prompt(spec, str(local_project))
    assert prompt.target == "npx"
    assert prompt.args == (
        "-y",
        "example-mcp",
        "--token",
        "***",
        "--password=***",
        "***",
        "--url=https://example.test",
    )
    assert "fake" not in repr(prompt)
    assert spec.args[3] == "fake-token" and spec.args[5] == "fake-env"
