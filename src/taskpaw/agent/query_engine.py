from __future__ import annotations

import asyncio
from contextlib import aclosing

from taskpaw.agent.agent import Agent
from taskpaw.agent.orchestrator import AgentOrchestrator
from taskpaw.agent.plan_execute import PlanExecuteAgent
from taskpaw.config import TaskPawConfig
from taskpaw.llm.base import LlmClient
from taskpaw.prompt import PromptAssembler
from taskpaw.tools.registry import ToolRegistry
from taskpaw.types import Message, QueryResult, Usage
from taskpaw.web.state import SessionSafety


class QueryEngine:
    def __init__(
        self,
        *,
        llm_client: LlmClient,
        tool_registry: ToolRegistry,
        config: TaskPawConfig,
        cwd: str,
        approval_callback=None,
        security: SessionSafety | None = None,
    ):
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.config = config
        self.cwd = cwd
        self.approval_callback = approval_callback
        self.security = security
        self.system_prompt = PromptAssembler(
            config=config,
            cwd=cwd,
            tool_names=tool_registry.list_names(),
            model=llm_client.model_name,
            provider=llm_client.provider_name,
        ).build_static()

    async def ask(self, message: str, history: list[Message] | None = None):
        agent = Agent(
            llm_client=self.llm_client,
            tool_registry=self.tool_registry,
            system_prompt=self.system_prompt,
            cwd=self.cwd,
            config=self.config,
            approval_callback=self.approval_callback,
            security=self.security,
            history=history,
        )
        async with aclosing(agent.run(message)) as events:
            async for event in events:
                yield event

    async def plan(self, message: str):
        agent = PlanExecuteAgent(
            llm_client=self.llm_client,
            tool_registry=self.tool_registry,
            config=self.config,
            cwd=self.cwd,
            approval_callback=self.approval_callback,
            security=self.security,
        )
        async with aclosing(agent.run(message)) as events:
            async for event in events:
                yield event

    async def team(self, message: str, *, worker_mode: str = "react"):
        orchestrator = AgentOrchestrator(
            llm_client=self.llm_client,
            tool_registry=self.tool_registry,
            config=self.config,
            cwd=self.cwd,
            approval_callback=self.approval_callback,
            default_worker_mode=worker_mode,
            security=self.security,
        )
        async with aclosing(orchestrator.run(message)) as events:
            async for event in events:
                yield event

    async def ask_complete_async(
        self,
        message: str,
        history: list[Message] | None = None,
    ) -> QueryResult:
        text = ""
        tokens = 0
        turns = 0
        usage = Usage()
        cost = {}
        stop_reason = "end_turn"
        async with aclosing(self.ask(message, history)) as task_events:
            async for event in task_events:
                if event.get("type") == "text_delta":
                    text += str(event.get("text") or "")
                elif event.get("type") == "error":
                    raise event["error"]
                elif event.get("type") == "done":
                    tokens = int(event.get("total_tokens") or 0)
                    turns = int(event.get("total_turns") or 0)
                    usage = Usage.from_mapping(event.get("usage") or {})
                    cost = dict(event.get("cost") or {})
                    stop_reason = str(event.get("stop_reason") or "end_turn")
        return QueryResult(
            text=text,
            total_tokens=tokens,
            turns=turns,
            usage=usage,
            cost=cost,
            stop_reason=stop_reason,
        )

    async def plan_complete_async(self, message: str) -> QueryResult:
        return await self._complete_from_events(self.plan(message))

    async def team_complete_async(self, message: str, *, worker_mode: str = "react") -> QueryResult:
        return await self._complete_from_events(self.team(message, worker_mode=worker_mode))

    def ask_complete(self, message: str, history: list[Message] | None = None) -> QueryResult:
        return asyncio.run(self.ask_complete_async(message, history))

    def plan_complete(self, message: str) -> QueryResult:
        return asyncio.run(self.plan_complete_async(message))

    def team_complete(self, message: str, *, worker_mode: str = "react") -> QueryResult:
        return asyncio.run(self.team_complete_async(message, worker_mode=worker_mode))

    async def _complete_from_events(self, events) -> QueryResult:
        text = ""
        tokens = 0
        turns = 0
        usage = Usage()
        cost = {}
        stop_reason = "end_turn"
        async with aclosing(events) as task_events:
            async for event in task_events:
                if event.get("type") == "text_delta":
                    text += str(event.get("text") or "")
                elif event.get("type") == "error":
                    raise event["error"]
                elif event.get("type") == "done":
                    tokens += int(event.get("total_tokens") or 0)
                    turns += int(event.get("total_turns") or 0)
                    usage = usage + Usage.from_mapping(event.get("usage") or {})
                    cost = dict(event.get("cost") or cost)
                    stop_reason = str(event.get("stop_reason") or stop_reason)
        return QueryResult(
            text=text,
            total_tokens=tokens,
            turns=turns,
            usage=usage,
            cost=cost,
            stop_reason=stop_reason,
        )
