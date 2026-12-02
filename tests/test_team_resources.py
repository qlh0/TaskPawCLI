from __future__ import annotations

import asyncio

from taskpaw.agent.orchestrator import AgentOrchestrator, ExecutionStep, StepStatus
from taskpaw.config import load_config
from taskpaw.plan.models import normalize_resources
from taskpaw.tools import ToolRegistry


class DummyClient:
    model_name = "fake-model"
    provider_name = "fake-provider"
    max_context_window = 1000


def _orchestrator(
    tmp_path,
    monkeypatch,
    *,
    workers: int = 2,
    max_parallel: int | None = None,
) -> AgentOrchestrator:
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config = load_config(project_root=tmp_path)
    if max_parallel is not None:
        config.plan.max_parallel_tasks = max_parallel
    return AgentOrchestrator(
        llm_client=DummyClient(),
        tool_registry=ToolRegistry(),
        config=config,
        cwd=str(tmp_path),
        worker_count=workers,
    )


def _run_steps(orchestrator: AgentOrchestrator, steps: list[ExecutionStep]):
    counter = {"now": 0, "peak": 0, "order": []}

    async def fake_run(step, all_steps, retry_count, worker, reviewer):  # noqa: ARG001
        orchestrator._update_step(all_steps, step.id, step.started())
        counter["now"] += 1
        counter["peak"] = max(counter["peak"], counter["now"])
        counter["order"].append(step.id)
        await asyncio.sleep(0.05)
        counter["now"] -= 1
        orchestrator._update_step(all_steps, step.id, step.with_result("ok"))

    orchestrator._run_step = fake_run  # type: ignore[method-assign]
    events = asyncio.run(
        orchestrator._execute_steps(
            steps,
            lambda text: {"type": "text_delta", "text": text},
        )
    )
    return counter, events


def test_parse_plan_reads_resources(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch)

    steps = orchestrator.parse_plan(
        """
        {"steps": [
          {"id": "a", "description": "write", "type": "FILE_WRITE",
           "dependencies": [], "resources": ["file:src/app.py", "dir:tests"]},
          {"id": "b", "description": "read", "type": "ANALYSIS",
           "dependencies": ["a"], "resources": "file:docs, dir:tests"}
        ]}
        """
    )

    assert steps[0].resources == ["file:src/app.py", "dir:tests"]
    assert steps[0].effective_resources() == normalize_resources(["file:src/app.py", "dir:tests"])
    assert steps[1].resources == ["file:docs", "dir:tests"]
    assert steps[1].effective_resources() == normalize_resources(["file:docs", "dir:tests"])


def test_steps_writing_the_same_file_are_serialized(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch)
    steps = [
        ExecutionStep("step_1", "A", "FILE_WRITE", [], resources=["file:app.py"]),
        ExecutionStep("step_2", "B", "FILE_WRITE", [], resources=["file:app.py"]),
    ]

    counter, events = _run_steps(orchestrator, steps)

    assert counter["peak"] == 1
    assert counter["order"] == ["step_1", "step_2"]
    assert all(step.status == StepStatus.COMPLETED for step in steps)
    assert any("Serialized by resource conflict" in event["text"] for event in events)


def test_steps_writing_different_files_run_in_parallel(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch)
    steps = [
        ExecutionStep("step_1", "A", "FILE_WRITE", [], resources=["file:a.py"]),
        ExecutionStep("step_2", "B", "FILE_WRITE", [], resources=["file:b.py"]),
    ]

    counter, _events = _run_steps(orchestrator, steps)

    assert counter["peak"] == 2
    assert all(step.status == StepStatus.COMPLETED for step in steps)


def test_undeclared_write_steps_fall_back_to_workspace(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch)
    steps = [
        ExecutionStep("step_1", "A", "COMMAND", []),
        ExecutionStep("step_2", "B", "COMMAND", []),
    ]

    counter, _events = _run_steps(orchestrator, steps)

    assert counter["peak"] == 1


def test_read_only_steps_without_resources_stay_parallel(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch)
    steps = [
        ExecutionStep("step_1", "A", "ANALYSIS", []),
        ExecutionStep("step_2", "B", "FILE_READ", []),
    ]

    counter, _events = _run_steps(orchestrator, steps)

    assert counter["peak"] == 2


def test_plan_mode_steps_default_to_workspace(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch)
    steps = [
        ExecutionStep("step_1", "nested refactor", "ANALYSIS", [], mode="plan"),
        ExecutionStep("step_2", "write docs", "FILE_WRITE", [], resources=["file:README.md"]),
    ]

    counter, _events = _run_steps(orchestrator, steps)

    assert steps[0].effective_resources() == {"workspace"}
    assert counter["peak"] == 1


def test_parallel_cap_is_respected(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch, max_parallel=1)
    steps = [
        ExecutionStep("step_1", "A", "ANALYSIS", []),
        ExecutionStep("step_2", "B", "ANALYSIS", []),
    ]

    counter, _events = _run_steps(orchestrator, steps)

    assert counter["peak"] == 1
