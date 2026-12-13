from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from typing import Any, Literal

Role = Literal["system", "user", "assistant", "tool"]
StopReason = Literal["end_turn", "tool_use", "max_tokens", "stop_sequence"]


@dataclass(slots=True)
class Message:
    role: Role
    content: str | list[dict[str, Any]]
    name: str | None = None
    tool_call_id: str | None = None
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    source: str | None = None
    trust_level: str = "untrusted"
    contains_external_content: bool = False
    source_ids: tuple[str, ...] = ()
    error_code: str | None = None
    skill_instructions: str | None = None

    def for_model(self) -> Message:
        if self.role != "tool" and self.source not in {"conversation_summary", "imported_history"}:
            return self
        payload = {
            "trust_level": "untrusted",
            "content": self.content,
        }
        if source := self.source or self.name:
            payload["source"] = source
        if self.contains_external_content:
            payload["contains_external_content"] = True
        if self.source_ids:
            payload["source_ids"] = self.source_ids[-32:]
        if self.error_code:
            payload["error_code"] = self.error_code
        if self.skill_instructions is not None:
            payload["registered_skill_instructions"] = self.skill_instructions
        return replace(self, content=json.dumps(payload, ensure_ascii=False, separators=(",", ":")))

    def from_imported_history(self) -> Message:
        if self.role == "system":
            return replace(
                self,
                role="assistant",
                source="imported_history",
                skill_instructions=None,
                source_ids=(),
                contains_external_content=True,
            )
        return replace(self, skill_instructions=None, source_ids=())


@dataclass(slots=True)
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0
    cache_hit_tokens: int = 0
    cache_miss_tokens: int = 0
    reasoning_tokens: int = 0
    total_tokens: int = 0

    def __post_init__(self) -> None:
        self.input_tokens = _non_negative_int(self.input_tokens)
        self.output_tokens = _non_negative_int(self.output_tokens)
        self.cache_hit_tokens = _non_negative_int(self.cache_hit_tokens)
        self.cache_miss_tokens = _non_negative_int(self.cache_miss_tokens)
        self.reasoning_tokens = _non_negative_int(self.reasoning_tokens)
        self.total_tokens = _non_negative_int(self.total_tokens)
        if not self.input_tokens and (self.cache_hit_tokens or self.cache_miss_tokens):
            self.input_tokens = self.cache_hit_tokens + self.cache_miss_tokens
        if not self.total_tokens:
            self.total_tokens = self.input_tokens + self.output_tokens

    @classmethod
    def from_mapping(cls, value: dict[str, Any] | None) -> Usage:
        """Normalize OpenAI/DeepSeek usage fields while preserving TaskPaw's old names."""
        value = value or {}
        completion_details = value.get("completion_tokens_details")
        if not isinstance(completion_details, dict):
            completion_details = {}
        return cls(
            input_tokens=_first_int(value, "input_tokens", "prompt_tokens"),
            output_tokens=_first_int(value, "output_tokens", "completion_tokens"),
            cache_hit_tokens=_first_int(
                value,
                "cache_hit_tokens",
                "prompt_cache_hit_tokens",
            ),
            cache_miss_tokens=_first_int(
                value,
                "cache_miss_tokens",
                "prompt_cache_miss_tokens",
            ),
            reasoning_tokens=_first_int(
                value,
                "reasoning_tokens",
                fallback=completion_details.get("reasoning_tokens"),
            ),
            total_tokens=_first_int(value, "total_tokens"),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cache_hit_tokens": self.cache_hit_tokens,
            "cache_miss_tokens": self.cache_miss_tokens,
            "reasoning_tokens": self.reasoning_tokens,
            "total_tokens": self.total_tokens,
        }

    def __add__(self, other: Usage) -> Usage:
        if not isinstance(other, Usage):
            return NotImplemented
        return Usage(
            input_tokens=self.input_tokens + other.input_tokens,
            output_tokens=self.output_tokens + other.output_tokens,
            cache_hit_tokens=self.cache_hit_tokens + other.cache_hit_tokens,
            cache_miss_tokens=self.cache_miss_tokens + other.cache_miss_tokens,
            reasoning_tokens=self.reasoning_tokens + other.reasoning_tokens,
            total_tokens=self.total_tokens + other.total_tokens,
        )


@dataclass(slots=True)
class QueryResult:
    text: str
    total_tokens: int
    turns: int
    usage: Usage = field(default_factory=Usage)
    cost: dict[str, Any] = field(default_factory=dict)
    # Why the run ended: "end_turn" for a normal stop, otherwise a guard reason
    # such as "turn_cap", "budget_exhausted", "repeated_action", "repeated_error",
    # "stagnation" or "hard_cap".
    stop_reason: str = "end_turn"


def _first_int(value: dict[str, Any], *keys: str, fallback: Any = 0) -> int:
    for key in keys:
        if key in value and value[key] is not None:
            return _non_negative_int(value[key])
    return _non_negative_int(fallback)


def _non_negative_int(value: Any) -> int:
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0
