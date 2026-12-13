from __future__ import annotations

import asyncio
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field

import httpx

from taskpaw.config import TaskPawConfig, WebConfig
from taskpaw.web.security import NetworkPolicyError, normalize_url

_USER_URL = re.compile(r"(?<![A-Za-z0-9_:/])https?://[^\s<>\x22`“”。，；！、）】」]+", re.I)


@dataclass(slots=True, weakref_slot=True)
class SessionSafety:
    has_external_content: bool = False
    on_external: Callable[[], None] | None = field(default=None, repr=False)
    web_budget_unknown: bool = False

    def mark_external(self) -> None:
        if not self.has_external_content:
            self.has_external_content = True
            if self.on_external is not None:
                self.on_external()

    def start_web_task(self, text: str, config: TaskPawConfig) -> WebTask:
        state = WebTask.from_user(text, config)
        state.budget_unknown = self.web_budget_unknown
        return state


@dataclass(slots=True)
class WebTask:
    config: WebConfig = field(default_factory=WebConfig)
    tool_concurrency: int = 4
    sources: dict[str, str] = field(default_factory=dict, init=False)
    observed_sources: dict[str, None] = field(default_factory=dict, init=False)
    search_calls: int = field(default=0, init=False)
    fetch_calls: int = field(default=0, init=False)
    attempts: int = field(default=0, init=False)
    bytes_received: int = field(default=0, init=False)
    budget_unknown: bool = field(default=False, init=False)
    slots: asyncio.Semaphore = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.slots = asyncio.Semaphore(
            max(1, min(self.config.max_concurrent_web, self.tool_concurrency))
        )

    @classmethod
    def from_user(cls, text: str, config: TaskPawConfig | None = None) -> WebTask:
        state = cls(config.web, config.tools.max_concurrent_read) if config is not None else cls()
        for match in _USER_URL.finditer(text):
            raw = match.group()
            prefix = text[match.start() - 1] if match.start() else ""
            if prefix == "(" and raw.endswith(")") and raw.count(")") > raw.count("("):
                raw = raw[:-1]
            if prefix == "'" and raw.endswith("'"):
                raw = raw[:-1]
            try:
                state.register(normalize_url(raw))
            except NetworkPolicyError:
                continue
        return state

    def register(self, url: httpx.URL) -> str:
        key = str(url)
        if key not in self.sources:
            self.sources[key] = f"web_{uuid.uuid4().hex}"
        return self.sources[key]

    def allows(self, url: httpx.URL) -> bool:
        return str(url) in self.sources

    def reserve_call(self, kind: str) -> None:
        if self.budget_unknown:
            raise NetworkPolicyError("BUDGET_EXCEEDED", "Previous Web budget usage is unknown.")
        # These synchronous mutations are atomic among the task's asyncio children.
        if kind == "search":
            if self.search_calls >= self.config.max_search_calls:
                raise NetworkPolicyError("BUDGET_EXCEEDED", "Task Web search budget exhausted.")
            self.search_calls += 1
        else:
            if self.fetch_calls >= self.config.max_fetch_calls:
                raise NetworkPolicyError("BUDGET_EXCEEDED", "Task Web fetch budget exhausted.")
            self.fetch_calls += 1

    def reserve_attempt(self) -> None:
        if self.budget_unknown:
            raise NetworkPolicyError("BUDGET_EXCEEDED", "Previous Web budget usage is unknown.")
        self.check_remaining(1)
        if self.attempts >= self.config.max_http_attempts:
            raise NetworkPolicyError("BUDGET_EXCEEDED", "Task Web request budget exhausted.")
        self.attempts += 1

    def check_remaining(self, size: int) -> None:
        if self.bytes_received + size > self.config.max_task_response_bytes:
            raise NetworkPolicyError("BUDGET_EXCEEDED", "Task Web download budget exhausted.")

    def count_received(self, size: int) -> None:
        self.bytes_received += size
        self.check_remaining(0)


def require_authorized(url: httpx.URL, task: WebTask | None) -> str:
    if task is None or not task.allows(url):
        raise NetworkPolicyError("URL_NOT_AUTHORIZED", "Web URL is not authorized for this task.")
    return task.sources[str(url)]
