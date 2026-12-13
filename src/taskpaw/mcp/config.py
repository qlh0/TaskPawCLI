from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class McpServerSpec:
    name: str
    type: str = "stdio"
    command: str | None = None
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    cwd: str | None = None
    url: str | None = None
    headers: dict[str, str] = field(default_factory=dict)
    enabled: bool = True
    startup_timeout: float = 30.0
    request_timeout: float = 30.0
    tool_timeout: float = 60.0
    reconnect_attempts: int = 3
    private_arg_indexes: frozenset[int] = field(default_factory=frozenset)


def load_mcp_server_specs(
    project_root: str | Path, *, errors: dict[str, str] | None = None
) -> dict[str, McpServerSpec]:
    root = Path(project_root).resolve()
    merged: dict[str, Any] = {}
    for path in [Path.home() / ".taskpaw" / "mcp.json", root / ".taskpaw" / "mcp.json"]:
        data = _read_json(path)
        if not data:
            continue
        servers = data.get("mcpServers", data)
        if isinstance(servers, dict):
            merged.update(servers)
    specs = {}
    for name, raw in merged.items():
        if isinstance(raw, dict):
            try:
                specs[name] = _spec_from_raw(name, raw, root)
            except (TypeError, ValueError):
                if errors is not None:
                    errors[name] = "MCP_INVALID_CONFIG: Invalid server configuration."
    return specs


def write_chrome_devtools_config(
    *,
    scope_root: str | Path | None = None,
    browser_url: str | None = None,
    headless: bool = False,
    slim: bool = False,
    no_usage_statistics: bool = True,
) -> Path:
    root = Path(scope_root).resolve() if scope_root else Path.home()
    config_dir = root / ".taskpaw"
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / "mcp.json"
    data = _read_json(path) or {"mcpServers": {}}
    servers = data.setdefault("mcpServers", {})
    args = ["-y", "chrome-devtools-mcp@latest"]
    if no_usage_statistics:
        args.append("--no-usage-statistics")
    if slim:
        args.append("--slim")
    if headless:
        args.append("--headless")
    if browser_url:
        args.append(f"--browser-url={browser_url}")
    servers["chrome-devtools"] = {
        "type": "stdio",
        "command": "npx",
        "args": args,
    }
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _spec_from_raw(name: str, raw: dict[str, Any], project_root: Path) -> McpServerSpec:
    default_type = "streamable_http" if raw.get("url") else "stdio"
    server_type = str(raw.get("type") or raw.get("transport") or default_type)
    env = {
        key: _expand(str(value), project_root) for key, value in dict(raw.get("env") or {}).items()
    }
    raw_args = [str(arg) for arg in raw.get("args") or []]
    args = [_expand(arg, project_root) for arg in raw_args]
    private_args = frozenset(
        index
        for index, arg in enumerate(raw_args)
        if set(re.findall(r"\$\{([^}]+)\}", arg)) - {"PROJECT_DIR", "HOME"}
    )
    cwd = raw.get("cwd")
    attempts = raw.get("reconnect_attempts", 3)
    if type(attempts) is not int or not 0 <= attempts <= 3:
        raise ValueError("Invalid reconnect_attempts")
    legacy_timeout = raw.get("timeout", 30.0)
    return McpServerSpec(
        name=name,
        type=server_type,
        command=_expand(str(raw["command"]), project_root) if raw.get("command") else None,
        args=args,
        env=env,
        cwd=_expand(str(cwd), project_root) if cwd else None,
        url=_expand(str(raw["url"]), project_root) if raw.get("url") else None,
        headers={
            key: _expand(str(value), project_root)
            for key, value in dict(raw.get("headers") or {}).items()
        },
        enabled=bool(raw.get("enabled", True)),
        startup_timeout=_timeout(raw.get("startup_timeout", legacy_timeout)),
        request_timeout=_timeout(
            raw.get("request_timeout", raw.get("timeout", raw.get("startup_timeout", 30)))
        ),
        tool_timeout=_timeout(raw.get("tool_timeout", 60)),
        reconnect_attempts=attempts,
        private_arg_indexes=private_args,
    )


def _timeout(value: Any) -> float:
    if isinstance(value, bool):
        raise ValueError("Invalid timeout")
    seconds = float(value)
    if not math.isfinite(seconds) or not 0 < seconds <= 3600:
        raise ValueError("Invalid timeout")
    return seconds


def _expand(value: str, project_root: Path) -> str:
    replacements = {
        "PROJECT_DIR": str(project_root),
        "HOME": str(Path.home()),
    }

    def replace(match: re.Match[str]) -> str:
        name = match.group(1)
        return replacements.get(name, os.environ.get(name, ""))

    return re.sub(r"\$\{([^}]+)\}", replace, value)
