from __future__ import annotations

import hashlib
import json
import os
import tempfile
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import urlsplit

from taskpaw.mcp.config import McpServerSpec, _read_json


def effective_cwd(spec: McpServerSpec, project_root: str) -> str:
    return str((Path(project_root) / (spec.cwd or ".")).resolve())


def fingerprint(spec: McpServerSpec, project_root: str) -> str:
    identity = {
        "name": spec.name,
        "type": spec.type,
        "command": spec.command,
        "args": spec.args,
        "cwd": effective_cwd(spec, project_root) if spec.type in {"stdio", "local"} else spec.cwd,
        "url": spec.url,
        "env": spec.env,
        "headers": spec.headers,
    }
    serialized = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(serialized.encode()).hexdigest()


@dataclass(frozen=True)
class TrustPrompt:
    name: str
    transport: str
    target: str
    args: tuple[str, ...]
    cwd: str | None
    env_keys: tuple[str, ...]
    header_keys: tuple[str, ...]


TrustCallback = Callable[[TrustPrompt], bool | Awaitable[bool]]


def _http_origin(url: str) -> str:
    try:
        parts = urlsplit(url)
        host = parts.hostname
        if parts.scheme not in {"http", "https"} or not host:
            return "(invalid HTTP URL)"
        authority = f"[{host}]" if ":" in host else host
        if parts.port is not None:
            authority += f":{parts.port}"
        return f"{parts.scheme}://{authority}"
    except ValueError:
        return "(invalid HTTP URL)"


def _argument_preview(spec: McpServerSpec) -> tuple[str, ...]:
    preview = []
    redact_next = False
    for index, argument in enumerate(spec.args):
        flag, separator, value = argument.partition("=")
        normalized = flag.casefold().replace("_", "-")
        if redact_next or index in spec.private_arg_indexes:
            preview.append("***")
            redact_next = False
        elif flag in {"-H", "-u", "-p"} or (
            flag.startswith("--")
            and any(
                term in normalized
                for term in ("token", "password", "secret", "key", "auth", "credential", "header")
            )
        ):
            preview.append(f"{flag}=***" if separator else flag)
            redact_next = not separator
        elif argument.startswith(("-H", "-u", "-p")) or argument.casefold().startswith("bearer "):
            preview.append("***")
        elif "://" in argument:
            preview.append(
                f"{flag}={_http_origin(value)}"
                if flag.startswith("--") and separator
                else _http_origin(argument)
            )
        else:
            preview.append(argument)
    return tuple(preview)


def trust_prompt(spec: McpServerSpec, project_root: str) -> TrustPrompt:
    local = spec.type in {"stdio", "local"}
    return TrustPrompt(
        name=spec.name,
        transport=spec.type,
        target=(spec.command or "(no command)") if local else _http_origin(spec.url or ""),
        args=_argument_preview(spec) if local else (),
        cwd=effective_cwd(spec, project_root) if local else None,
        env_keys=tuple(sorted(spec.env)),
        header_keys=tuple(sorted(spec.headers)),
    )


class McpTrustStore:
    def __init__(self):
        self.path = Path.home() / ".taskpaw" / "mcp-trust.json"

    def _servers(self) -> dict:
        data = _read_json(self.path) or {}
        servers = data.get("servers")
        if type(data.get("version")) is int and data["version"] == 1 and isinstance(servers, dict):
            return servers
        return {}

    def trusts(self, name: str, digest: str) -> bool:
        entry = self._servers().get(name)
        return isinstance(entry, dict) and entry.get("fingerprint") == digest

    def save(self, name: str, digest: str) -> None:
        servers = self._servers()
        servers[name] = {"fingerprint": digest, "trusted_at": datetime.now(UTC).isoformat()}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, name = tempfile.mkstemp(dir=self.path.parent, prefix=".mcp-trust-")
        temporary = Path(name)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                json.dump({"version": 1, "servers": servers}, handle, indent=2)
                handle.write("\n")
            temporary.replace(self.path)
        finally:
            temporary.unlink(missing_ok=True)
