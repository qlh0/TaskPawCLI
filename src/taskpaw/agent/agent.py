"""agent.py — Core terminal Agent inspired by Claude Code.

Integrates LLM API, parses natural-language instructions, schedules command
and file operations via the tool system, and generates streaming responses.

Supports three execution modes:
    - react  : Standard ReAct loop (thought → tool → observation → answer)
    - plan   : Plan-then-execute with a DAG of sub-tasks
    - team   : Multi-agent orchestrator (planner → workers → reviewer)

All modes share the same streaming event protocol so callers can render
progress incrementally.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from contextlib import aclosing, suppress
from typing import Any, Literal

from taskpaw.agent.orchestrator import AgentOrchestrator
from taskpaw.agent.plan_execute import PlanExecuteAgent
from taskpaw.agent.query import query as _query
from taskpaw.config import TaskPawConfig
from taskpaw.llm.base import LlmClient
from taskpaw.policy.task_policy import TaskPolicy, initialize_task_policy
from taskpaw.prompt import PromptAssembler
from taskpaw.skill import SkillContextBuffer
from taskpaw.snapshot import SnapshotService
from taskpaw.tools.registry import ToolRegistry
from taskpaw.types import Message, QueryResult, Usage
from taskpaw.web.state import SessionSafety

AgentMode = Literal["react", "plan", "team"]


class Agent:
    """A terminal AI agent that connects an LLM to tools for task execution.

    The Agent owns the conversation history, manages context compression, and
    delegates the actual LLM-tool interaction loop to mode-specific runners.
    All ``run()`` methods yield the same streaming event protocol so that UI
    layers (REPL, CLI, or programmatic) can render progress uniformly.

    Typical usage::

        agent = Agent(
            llm_client=my_client,
            tool_registry=my_registry,
            config=my_config,
            cwd="/workspace",
        )
        async for event in agent.run("list all Python files"):
            if event["type"] == "text_delta":
                print(event["text"], end="")
    """

    def __init__(
        self,
        *,
        llm_client: LlmClient,
        tool_registry: ToolRegistry,
        config: TaskPawConfig,
        cwd: str,
        approval_callback: Callable | None = None,
        mode: AgentMode = "react",
        system_prompt: str | None = None,
        max_turns: int | None = None,
        max_plan_depth: int = 1,
        plan_approval_callback: Callable | None = None,
        security: SessionSafety | None = None,
        history: list[Message] | None = None,
    ) -> None:
        self.llm_client = llm_client
        self.tool_registry = tool_registry
        self.config = config
        self.cwd = cwd
        self.approval_callback = approval_callback
        self.mode = mode
        self.max_turns = max_turns or config.loop.max_turns
        self._max_turns_explicit = max_turns is not None
        self.max_plan_depth = max_plan_depth
        self.plan_approval_callback = plan_approval_callback

        # Build the base system prompt from personality profile and config.
        self.system_prompt = (
            system_prompt
            or PromptAssembler(
                config=config,
                cwd=cwd,
                tool_names=tool_registry.list_names(),
                model=llm_client.model_name,
                provider=llm_client.provider_name,
            ).build_static()
        )

        # Conversation state.
        self._history = (
            list(history or []) if security is not None
            else [item.from_imported_history() for item in history or ()]
        )
        self.security = security if security is not None else SessionSafety(bool(history))
        self.skill_context_buffer = SkillContextBuffer()

        # Accumulated usage / cost across all turns of the session.
        self.last_usage = Usage()
        self.last_cost: dict[str, Any] = {}

        # Validate configuration.
        self._validate_config()

    # ------------------------------------------------------------------
    # Public API — run the agent
    # ------------------------------------------------------------------

    async def run(self, message: str) -> AsyncIterator[dict[str, Any]]:
        """Execute *message* and yield streaming events.

        Events follow this protocol (``type`` field determines the shape):

        ``text_delta``
            {"type": "text_delta", "text": "..."}
        ``thinking_delta``
            {"type": "thinking_delta", "thinking": "..."}
        ``tool_call``
            {"type": "tool_call", "name": "...", "input": {...}}
        ``tool_result``
            {"type": "tool_result", "name": "...", "result": "...", "is_error": bool}
        ``usage``
            {"type": "usage", "usage": {...}}
        ``turn_complete``
            {"type": "turn_complete", "turn": int, "stop_reason": str}
        ``context_compressed``
            {"type": "context_compressed", "before_tokens": ..., "after_tokens": ...,
             "summarized_messages": int, "stage": str, "cleared_tool_results": int}
        ``error``
            {"type": "error", "error": Exception}
        ``done``
            {"type": "done", "total_turns": int, "total_tokens": int,
             "usage": {...}, "cost": {...}, "messages": [Message, ...]}
        """
        snapshot = SnapshotService(self.cwd)
        with suppress(Exception):
            snapshot.create("pre-turn")

        try:
            task_policy = await initialize_task_policy(self.llm_client, self.tool_registry, message)
            if self.mode == "plan":
                events = self._run_plan(message, task_policy)
            elif self.mode == "team":
                events = self._run_team(message, task_policy)
            else:
                events = self._run_react(message, task_policy)
            async with aclosing(events):
                async for event in events:
                    yield event
        finally:
            with suppress(Exception):
                snapshot.create("post-turn")

    async def run_complete(self, message: str) -> QueryResult:
        """Run the agent synchronously (collect all events) and return a result."""
        text = ""
        tokens = 0
        turns = 0
        usage = Usage()
        cost: dict[str, Any] = {}
        stop_reason = "end_turn"
        async for event in self.run(message):
            event_type = event.get("type")
            if event_type == "text_delta":
                text += str(event.get("text") or "")
            elif event_type == "error":
                raise event["error"]  # type: ignore[arg-type]
            elif event_type == "done":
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

    # ------------------------------------------------------------------
    # History management
    # ------------------------------------------------------------------

    def clear_history(self) -> None:
        """Reset conversation history and skill context buffer."""
        self._history = []
        self.security = SessionSafety()
        self.skill_context_buffer.clear()
        self.last_usage = Usage()
        self.last_cost = {}

    @property
    def history(self) -> list[Message]:
        return self._history

    @history.setter
    def history(self, imported: list[Message]) -> None:
        self._history = [item.from_imported_history() for item in imported]
        if imported:
            self.security.mark_external()

    # ------------------------------------------------------------------
    # Mode runners
    # ------------------------------------------------------------------

    async def _run_react(
        self, message: str, task_policy: TaskPolicy | None
    ) -> AsyncIterator[dict[str, Any]]:
        """Standard ReAct loop (the default and most common mode).

        The loop itself lives in :func:`taskpaw.agent.query.query` so that every
        mode (react, plan, team) shares the same guard rails and event protocol.
        """

        async for event in _query(
            llm_client=self.llm_client,
            tool_registry=self.tool_registry,
            system_prompt=self.system_prompt,
            user_message=message,
            history=self.history,
            cwd=self.cwd,
            config=self.config,
            approval_callback=self.approval_callback,
            skill_context_buffer=self.skill_context_buffer,
            security=self.security,
            web_task=self.security.start_web_task(message, self.config),
            task_policy=task_policy,
            max_turns=self.max_turns if self._max_turns_explicit else None,
        ):
            if event.get("type") == "done":
                self._history = list(event.get("messages") or [])
                self.last_usage = Usage.from_mapping(event.get("usage") or {})
                self.last_cost = dict(event.get("cost") or {})
            yield event

    async def _run_plan(
        self, message: str, task_policy: TaskPolicy | None
    ) -> AsyncIterator[dict[str, Any]]:
        """Plan-then-execute mode: the planner creates a DAG, then workers run it."""
        agent = PlanExecuteAgent(
            llm_client=self.llm_client,
            tool_registry=self.tool_registry,
            config=self.config,
            cwd=self.cwd,
            approval_callback=self.approval_callback,
            max_task_turns=self.max_turns,
            plan_approval_callback=self.plan_approval_callback,
            task_policy=task_policy,
            security=self.security,
        )
        agent.history = list(self.history)

        async with aclosing(agent.run(message)) as events:
            async for event in events:
                if event.get("type") == "done":
                    self._history = list(event.get("messages") or [])
                    self.last_usage = Usage.from_mapping(event.get("usage") or {})
                    self.last_cost = dict(event.get("cost") or {})
                yield event

    async def _run_team(
        self, message: str, task_policy: TaskPolicy | None
    ) -> AsyncIterator[dict[str, Any]]:
        """Multi-agent team mode: planner → parallel workers → reviewer."""
        orchestrator = AgentOrchestrator(
            llm_client=self.llm_client,
            tool_registry=self.tool_registry,
            config=self.config,
            cwd=self.cwd,
            approval_callback=self.approval_callback,
            plan_approval_callback=self.plan_approval_callback,
            task_policy=task_policy,
            default_worker_mode="react",
            security=self.security,
        )
        async with aclosing(orchestrator.run(message)) as events:
            async for event in events:
                if event.get("type") == "done":
                    self._history = list(event.get("messages") or [])
                    self.last_usage = Usage.from_mapping(event.get("usage") or {})
                    self.last_cost = dict(event.get("cost") or {})
                yield event

    # ------------------------------------------------------------------
    # Configuration helpers
    # ------------------------------------------------------------------

    def _validate_config(self) -> None:
        """Raise early if the configuration is obviously wrong."""
        if not self.config.llm.api_key:
            raise ValueError(
                "LLM API key is not configured. "
                "Set TASKPAW_API_KEY (or DEEPSEEK_API_KEY / GLM_API_KEY / etc.) "
                "in the environment or in ~/.taskpaw/config.json."
            )
        if not self.llm_client.max_context_window:
            raise ValueError(
                "LLM context window is not configured. "
                "Set a TASKPAW_CONTEXT_WINDOW environment variable or configure "
                "it in ~/.taskpaw/config.json."
            )
