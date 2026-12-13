"""cli.py — TaskPaw terminal AI agent CLI entry point.

Inspired by Claude Code: a terminal-native AI agent that understands your
workspace, executes commands, edits files, and answers questions — all from
the command line.

Usage modes::

    # Interactive REPL (default)
    taskpaw
    taskpaw --api-key sk-xxx
    taskpaw --model deepseek-chat --provider deepseek

    # Single-shot prompt
    taskpaw -p "list all Python files"
    taskpaw -p "refactor this module" --mode plan

    # Tooling
    taskpaw doctor              # system health check
    taskpaw serve               # Runtime HTTP API
    taskpaw mcp serve           # Expose tools via MCP
    taskpaw mcp init-chrome     # Configure Chrome DevTools MCP
"""

from __future__ import annotations

import asyncio
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Annotated

import typer
from rich.console import Console
from rich.table import Table

from taskpaw import __version__
from taskpaw.agent import QueryEngine
from taskpaw.bootstrap import build_tool_registry
from taskpaw.config import get_config_paths, load_config
from taskpaw.entrypoints.repl import start_repl
from taskpaw.llm import create_llm_client
from taskpaw.mcp import load_mcp_server_specs, serve_http, serve_stdio, write_chrome_devtools_config
from taskpaw.mcp.trust import trust_prompt
from taskpaw.memory import MemoryManager, create_embedder
from taskpaw.plan.store import PlanStore
from taskpaw.rag import CodeIndex
from taskpaw.runtime import RuntimeApiServer
from taskpaw.runtime.api import runtime_api_key

app = typer.Typer(
    name="taskpaw",
    help="TaskPawCLI — terminal AI agent in Python (Claude Code alternative)",
    invoke_without_command=True,
    no_args_is_help=False,
)
mcp_app = typer.Typer(help="MCP server management")
app.add_typer(mcp_app, name="mcp")
plan_app = typer.Typer(help="Inspect stored Plan-mode history")
app.add_typer(plan_app, name="plan")
memory_app = typer.Typer(help="Long-term memory utilities")
app.add_typer(memory_app, name="memory")
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        typer.echo(f"taskpaw {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    ctx: typer.Context,
    # --- Interaction mode ---
    prompt: Annotated[
        str | None,
        typer.Option("-p", "--prompt", help="Single prompt (non-interactive mode)"),
    ] = None,
    # --- LLM configuration ---
    api_key: Annotated[
        str | None,
        typer.Option("--api-key", help="LLM API key (overrides env/config)"),
    ] = None,
    model: Annotated[
        str | None,
        typer.Option("-m", "--model", help="Override LLM model name"),
    ] = None,
    provider: Annotated[
        str | None,
        typer.Option("--provider", help="Override LLM provider (e.g. deepseek, glm)"),
    ] = None,
    base_url: Annotated[
        str | None,
        typer.Option("--base-url", help="Override LLM API base URL"),
    ] = None,
    # --- Rendering ---
    plain: Annotated[
        bool,
        typer.Option("--plain", help="Use plain text rendering (no rich formatting)"),
    ] = False,
    # --- Agent mode ---
    mode: Annotated[
        str | None,
        typer.Option("--mode", help="Agent mode: react, plan, or team"),
    ] = None,
    worker_mode: Annotated[
        str,
        typer.Option("--worker-mode", help="Sub-Agent worker mode in team runs: react or plan"),
    ] = "react",
    # --- Output ---
    json_output: Annotated[
        bool,
        typer.Option("--json", help="Emit result, usage, and cost as JSON (single-prompt only)"),
    ] = False,
    # --- Workspace ---
    cwd: Annotated[
        Path | None,
        typer.Option("--cwd", help="Working directory (default: current dir)"),
    ] = None,
    # --- Version ---
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version_callback, is_eager=True, help="Show version"),
    ] = False,
) -> None:
    """TaskPaw — a terminal AI agent that works in your workspace.

    Start an interactive session (default), run a single prompt with -p,
    or use the subcommands for diagnostics, serving, and MCP management.
    """
    _ = version
    if ctx.invoked_subcommand is not None:
        return

    root = (cwd or Path.cwd()).resolve()

    # Build overrides dict from all explicit CLI flags.
    overrides: dict = {}
    llm_overrides: dict = {}
    if api_key is not None:
        llm_overrides["api_key"] = api_key
    if provider is not None:
        llm_overrides["provider"] = provider
    if model is not None:
        llm_overrides["model"] = model
    if base_url is not None:
        llm_overrides["base_url"] = base_url
    if llm_overrides:
        overrides["llm"] = llm_overrides
    if plain:
        overrides["render_mode"] = "plain"

    config = load_config(project_root=root, overrides=overrides)
    if plain:
        config.render_mode = "plain"

    if prompt is not None:
        selected_mode = (mode or config.prompt.agent_mode or "react").lower()
        if selected_mode not in {"react", "plan", "team"}:
            raise typer.BadParameter("mode must be react, plan, or team", param_hint="--mode")
        if worker_mode not in {"react", "plan"}:
            raise typer.BadParameter(
                "worker-mode must be react or plan", param_hint="--worker-mode"
            )
        asyncio.run(
            _run_prompt(
                prompt,
                str(root),
                config,
                mode=selected_mode,
                worker_mode=worker_mode,
                json_output=json_output,
            )
        )
    else:
        asyncio.run(start_repl(str(root), config))


# ---------------------------------------------------------------------------
# Subcommands
# ---------------------------------------------------------------------------


@app.command("doctor")
def doctor(
    cwd: Annotated[Path | None, typer.Option("--cwd", help="Working directory")] = None,
) -> None:
    """Inspect the system: Python, uv, Node, API key, and config."""
    root = (cwd or Path.cwd()).resolve()
    config = load_config(project_root=root)
    checks = {
        "python": sys.version.split()[0],
        "uv": shutil.which("uv") or "missing",
        "node": _version_of("node"),
        "npx": shutil.which("npx") or "missing",
        "rg": shutil.which("rg") or "missing",
        "api_key": "configured" if config.llm.api_key else "missing",
        "provider": config.llm.provider,
        "model": config.llm.model,
        "cwd": str(root),
        "config_paths": [str(path) for path in get_config_paths(root)],
    }
    console.print_json(json.dumps(checks, ensure_ascii=False))


@app.command("serve")
def runtime_serve(
    http: Annotated[bool, typer.Option("--http", help="Serve Runtime API over HTTP")] = True,
    port: Annotated[int, typer.Option("--port", help="HTTP port")] = 8080,
    api_key: Annotated[
        str | None,
        typer.Option("--api-key", help="Runtime API key. Defaults to TASKPAW_RUNTIME_API_KEY."),
    ] = None,
    cwd: Annotated[Path | None, typer.Option("--cwd", help="Working directory")] = None,
) -> None:
    """Start the durable task runtime server (HTTP API)."""
    _ = http
    root = (cwd or Path.cwd()).resolve()
    config = load_config(project_root=root)
    try:
        key = runtime_api_key(api_key)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    RuntimeApiServer(cwd=str(root), config=config, api_key=key, port=port).serve_forever()


@app.command("worker")
def task_worker(
    workers: Annotated[int, typer.Option("--workers", help="Concurrent task workers")] = 2,
    cwd: Annotated[Path | None, typer.Option("--cwd", help="Working directory")] = None,
) -> None:
    """Consume durable background tasks without the HTTP API server."""
    if workers < 1:
        raise typer.BadParameter("workers must be at least 1")
    root = (cwd or Path.cwd()).resolve()
    config = load_config(project_root=root)
    RuntimeApiServer(
        cwd=str(root),
        config=config,
        api_key="worker-only-not-exposed",
        workers=workers,
    ).work_forever()


# ---------------------------------------------------------------------------
# MCP subcommands
# ---------------------------------------------------------------------------


@mcp_app.command("serve")
def mcp_serve(
    transport: Annotated[
        str,
        typer.Option("--transport", help="Transport type: stdio or http"),
    ] = "stdio",
    port: Annotated[int, typer.Option("--port", help="HTTP port")] = 3000,
    cwd: Annotated[Path | None, typer.Option("--cwd", help="Working directory")] = None,
) -> None:
    """Expose TaskPaw tools via the Model Context Protocol."""
    root = str((cwd or Path.cwd()).resolve())
    if transport == "http":
        serve_http(port=port, cwd=root)
    elif transport == "stdio":
        asyncio.run(serve_stdio(cwd=root))
    else:
        raise typer.BadParameter("transport must be stdio or http")


@mcp_app.command("init-chrome")
def mcp_init_chrome(
    scope: Annotated[
        str,
        typer.Option("--scope", help="Config scope: user or project"),
    ] = "project",
    cwd: Annotated[Path | None, typer.Option("--cwd", help="Working directory")] = None,
    browser_url: Annotated[
        str | None,
        typer.Option("--browser-url", help="Connect to an existing Chrome remote debugging URL"),
    ] = None,
    headless: Annotated[bool, typer.Option("--headless", help="Start Chrome headless")] = False,
    slim: Annotated[bool, typer.Option("--slim", help="Use Chrome DevTools slim mode")] = False,
) -> None:
    """Write Chrome DevTools MCP config to the project or user scope."""
    if scope not in {"user", "project"}:
        raise typer.BadParameter("scope must be user or project")
    root = None if scope == "user" else (cwd or Path.cwd()).resolve()
    path = write_chrome_devtools_config(
        scope_root=root,
        browser_url=browser_url,
        headless=headless,
        slim=slim,
    )
    typer.echo(f"Wrote Chrome DevTools MCP config to {path}")


@mcp_app.command("list")
def mcp_list(
    cwd: Annotated[Path | None, typer.Option("--cwd", help="Working directory")] = None,
) -> None:
    """List configured MCP servers."""
    root = (cwd or Path.cwd()).resolve()
    specs = load_mcp_server_specs(root)
    if not specs:
        typer.echo("No MCP servers configured.")
        return
    for spec in specs.values():
        preview = trust_prompt(spec, str(root))
        target = " ".join([preview.target, *(repr(arg) for arg in preview.args)])
        typer.echo(f"{spec.name}\t{spec.type}\t{target}")


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


async def _run_prompt(
    prompt: str,
    cwd: str,
    config,
    *,
    mode: str = "react",
    worker_mode: str = "react",
    json_output: bool = False,
) -> None:
    """Execute a single prompt and print the result."""
    config.render_mode = "plain"
    if not config.llm.api_key:
        typer.echo(
            "Fatal error: LLM API key is not configured. Set it with --api-key, "
            "via the TASKPAW_API_KEY environment variable, or in "
            "~/.taskpaw/config.json or .taskpaw/config.json.",
            err=True,
        )
        raise typer.Exit(1)
    async with build_tool_registry(config=config, cwd=cwd) as (registry, manager):
        if manager and manager.last_errors:
            for name, error in manager.last_errors.items():
                typer.echo(f"MCP server {name} failed to load: {error}", err=True)
        engine = QueryEngine(
            llm_client=create_llm_client(config.llm),
            tool_registry=registry,
            config=config,
            cwd=cwd,
        )
        try:
            if mode == "plan":
                result = await engine.plan_complete_async(prompt)
            elif mode == "team":
                result = await engine.team_complete_async(prompt, worker_mode=worker_mode)
            else:
                result = await engine.ask_complete_async(prompt)
        except Exception as exc:  # noqa: BLE001 - CLI should report model/config errors cleanly
            typer.echo(f"Fatal error: {exc}", err=True)
            raise typer.Exit(1) from exc
        if json_output:
            typer.echo(
                json.dumps(
                    {
                        "text": result.text,
                        "mode": mode,
                        "worker_mode": worker_mode if mode == "team" else None,
                        "turns": result.turns,
                        "total_tokens": result.total_tokens,
                        "usage": result.usage.to_dict(),
                        "cost": result.cost,
                        "stop_reason": result.stop_reason,
                    },
                    ensure_ascii=False,
                )
            )
        else:
            typer.echo(result.text)
            if result.stop_reason != "end_turn":
                typer.echo(
                    f"[guard] stopped early: {result.stop_reason} — the answer above may be "
                    "incomplete. Re-run with a higher turn budget or a narrower request.",
                    err=True,
                )


@app.command("index")
def index_code(
    path: Annotated[Path | None, typer.Argument(help="File or directory to index")] = None,
    rebuild: Annotated[
        bool, typer.Option("--rebuild", help="Rebuild the whole index instead of updating")
    ] = False,
    cwd: Annotated[Path | None, typer.Option("--cwd", help="Project directory")] = None,
) -> None:
    """Index the codebase for `search_code` (chunks + optional vectors)."""
    root = (cwd or Path.cwd()).resolve()
    config = load_config(project_root=root)
    index = CodeIndex(
        root,
        embedder=create_embedder(config),
        min_similarity=config.embeddings.min_similarity,
        candidate_depth=config.embeddings.candidate_depth,
        rrf_k=config.embeddings.rrf_k,
    )
    target = path or root
    count = index.rebuild(target) if rebuild else index.update(target)
    mode = "rebuilt" if rebuild else "updated"
    typer.echo(f"{mode} {count} code chunks")
    if index.vector_skip_reason:
        typer.echo(f"note: {index.vector_skip_reason}", err=True)


def _version_of(command: str) -> str:
    if not shutil.which(command):
        return "missing"
    try:
        result = subprocess.run(
            [command, "--version"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
    except Exception:  # noqa: BLE001
        return "unknown"
    return (result.stdout or result.stderr).strip() or "unknown"


# ---------------------------------------------------------------------------
# plan subcommands — inspect stored Plan-mode history
# ---------------------------------------------------------------------------


@plan_app.command("list")
def plan_list(
    limit: Annotated[int, typer.Option("--limit", help="How many plans to show")] = 20,
) -> None:
    """List recently stored plans."""
    plans = PlanStore().list_plans(limit=limit)
    if not plans:
        typer.echo("(no plans recorded yet)")
        return
    table = Table(title="Plans")
    table.add_column("plan_id")
    table.add_column("status")
    table.add_column("tasks", justify="right")
    table.add_column("tokens", justify="right")
    table.add_column("stop_reason")
    table.add_column("created")
    table.add_column("goal", overflow="fold")
    for plan in plans:
        table.add_row(
            str(plan.get("plan_id")),
            str(plan.get("status")),
            str(plan.get("task_count") or 0),
            str(plan.get("total_tokens") or 0),
            str(plan.get("stop_reason") or "-"),
            str(plan.get("created_at") or "")[:19].replace("T", " "),
            str(plan.get("goal") or ""),
        )
    console.print(table)


@plan_app.command("show")
def plan_show(
    plan_id: Annotated[str, typer.Argument(help="Plan id from `taskpaw plan list`")],
) -> None:
    """Show one plan and its task results."""
    plan = PlanStore().get_plan(plan_id)
    if not plan:
        typer.echo(f"plan not found: {plan_id}", err=True)
        raise typer.Exit(1)

    console.print(
        f"[bold]{plan['plan_id']}[/bold] · {plan['status']}"
        f" · stop_reason={plan.get('stop_reason') or '-'}"
        f" · tokens={plan.get('total_tokens') or 0}"
    )
    console.print(f"目标：{plan.get('goal') or ''}\n")

    table = Table(title="Tasks")
    table.add_column("task")
    table.add_column("status")
    table.add_column("tries", justify="right")
    table.add_column("tokens", justify="right")
    table.add_column("description", overflow="fold")
    table.add_column("detail", overflow="fold")
    for task in plan.get("tasks") or []:
        detail = task.get("error") or task.get("result_preview") or ""
        table.add_row(
            str(task.get("task_id")),
            str(task.get("status")),
            str(task.get("attempts") or 0),
            str(task.get("tokens") or 0),
            str(task.get("description") or ""),
            str(detail)[:200],
        )
    console.print(table)


@plan_app.command("events")
def plan_events(
    plan_id: Annotated[str, typer.Argument(help="Plan id from `taskpaw plan list`")],
    task: Annotated[str | None, typer.Option("--task", help="Filter by task id")] = None,
    limit: Annotated[int, typer.Option("--limit", help="Max events to show")] = 100,
) -> None:
    """Print the event timeline of one plan."""
    events = PlanStore().list_events(plan_id, task_id=task, limit=limit)
    if not events:
        typer.echo(f"(no events for {plan_id})")
        return
    for event in events:
        payload = json.dumps(event.get("payload") or {}, ensure_ascii=False)
        if len(payload) > 200:
            payload = payload[:197] + "..."
        when = str(event.get("created_at") or "")[11:19]
        task_id = str(event.get("task_id") or "-")
        console.print(
            f"{when} [{event.get('type')}] task={task_id} {payload}",
            markup=False,
            highlight=False,
        )


# ---------------------------------------------------------------------------
# memory subcommands
# ---------------------------------------------------------------------------


def _cli_memory_manager(config, root: Path) -> MemoryManager:
    return MemoryManager(
        config.memory.long_term_db_path,
        scope=str(root),
        max_entries=config.memory.max_long_term_entries,
        max_content_length=config.memory.max_memory_chars,
        embedder=create_embedder(config),
        embedding_min_similarity=config.embeddings.min_similarity,
        candidate_depth=config.embeddings.candidate_depth,
        rrf_k=config.embeddings.rrf_k,
    )


@memory_app.command("stats")
def memory_stats(
    cwd: Annotated[Path | None, typer.Option("--cwd", help="Project directory")] = None,
) -> None:
    """Show long-term memory counts and vector index status."""
    root = (cwd or Path.cwd()).resolve()
    config = load_config(project_root=root)
    manager = _cli_memory_manager(config, root)
    stats = manager.stats()
    payload = {
        **stats,
        "embeddings": {
            "enabled": config.embeddings.enabled,
            "model": config.embeddings.model if config.embeddings.enabled else None,
            "skip_reason": manager.vector_skip_reason or None,
        },
    }
    console.print_json(json.dumps(payload, ensure_ascii=False))


@memory_app.command("reindex")
def memory_reindex(
    cwd: Annotated[Path | None, typer.Option("--cwd", help="Project directory")] = None,
) -> None:
    """Rebuild memory vectors with the configured embedding model."""
    root = (cwd or Path.cwd()).resolve()
    config = load_config(project_root=root)
    manager = _cli_memory_manager(config, root)
    if manager.embedder is None:
        typer.echo(
            "Embeddings are disabled. Set embeddings.enabled=true in .taskpaw/config.json.",
            err=True,
        )
        raise typer.Exit(1)
    count = manager.reindex()
    typer.echo(f"Reindexed {count} memories with {manager.embedder.model_name}")
