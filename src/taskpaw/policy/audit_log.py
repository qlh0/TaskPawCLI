from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SENSITIVE_KEYS = (
    "token",
    "key",
    "password",
    "secret",
    "authorization",
    "bearer",
    "cookie",
    "credential",
    "header",
)


class AuditLog:
    def __init__(self, path: str | Path):
        self.path = Path(path).expanduser()

    def record(
        self,
        *,
        tool_name: str,
        input_data: dict[str, Any],
        outcome: str,
        approver: str,
        cwd: str,
        mcp_server_name: str | None = None,
        mcp_remote_tool_name: str | None = None,
        permission_source: str | None = None,
        approval_reasons: list[str] | None = None,
        error_code: str | None = None,
    ) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        event = {
            "timestamp": datetime.now(UTC).isoformat(),
            "tool_name": tool_name,
            "input": self.redact(input_data),
            "outcome": outcome,
            "approver": approver,
            "cwd": cwd,
        }
        if mcp_server_name is not None:
            event.update(
                mcp_server_name=mcp_server_name,
                mcp_remote_tool_name=mcp_remote_tool_name,
                permission_source=permission_source,
                approval_reasons=approval_reasons or [],
            )
        if error_code is not None:
            event["error_code"] = error_code
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(event, ensure_ascii=False) + "\n")

    def tail(self, limit: int = 20) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        lines = self.path.read_text(encoding="utf-8").splitlines()[-limit:]
        events = []
        for line in lines:
            try:
                events.append(json.loads(line))
            except json.JSONDecodeError:
                continue
        return events

    @staticmethod
    def redact(value: Any) -> Any:
        if isinstance(value, dict):
            redacted = {}
            for key, item in value.items():
                if any(marker in key.lower() for marker in SENSITIVE_KEYS):
                    redacted[key] = "***"
                else:
                    redacted[key] = AuditLog.redact(item)
            return redacted
        if isinstance(value, list):
            return [AuditLog.redact(item) for item in value]
        return value
