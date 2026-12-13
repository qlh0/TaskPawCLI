from __future__ import annotations

import asyncio

import pytest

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

    async def fake_run(step, all_steps, original_task, worker, reviewer):  # noqa: ARG001
        orchestrator._update_step(all_steps, step.id, step.started())
        counter["now"] += 1
        counter["peak"] = max(counter["peak"], counter["now"])
        counter["order"].append(step.id)
        await asyncio.sleep(0.05)
        counter["now"] -= 1
        orchestrator._update_step(all_steps, step.id, step.with_result("ok"))

    orchestrator._run_step = fake_run  # type: ignore[method-assign]

    async def run():
        return [
            event
            async for event in orchestrator._execute_steps(
                steps, original_task="Check resource scheduling"
            )
        ]

    events = asyncio.run(run())
    return counter, events


def _step(step_id: str, description: str, step_type: str, **kwargs) -> ExecutionStep:
    return ExecutionStep(
        step_id, description, step_type, [], acceptance_criteria=["Complete the step"], **kwargs
    )


def test_parse_plan_reads_resources(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch)

    steps = orchestrator.parse_plan(
        """
        {"steps": [
          {"id": "a", "description": "write", "type": "FILE_WRITE",
           "dependencies": [], "resources": ["file:src/app.py", "dir:tests"],
           "acceptance_criteria": ["Write requested files"]},
          {"id": "b", "description": "read", "type": "ANALYSIS",
           "dependencies": ["a"], "resources": "file:docs, dir:tests",
           "acceptance_criteria": ["Summarize requested files"]}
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
        _step("step_1", "A", "FILE_WRITE", resources=["file:app.py"]),
        _step("step_2", "B", "FILE_WRITE", resources=["file:app.py"]),
    ]

    counter, events = _run_steps(orchestrator, steps)

    assert counter["peak"] == 1
    assert counter["order"] == ["step_1", "step_2"]
    assert all(step.status == StepStatus.COMPLETED for step in steps)
    assert any("Waiting for conflicting resources" in event["text"] for event in events)


def test_steps_writing_different_files_run_in_parallel(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch)
    steps = [
        _step("step_1", "A", "FILE_WRITE", resources=["file:a.py"]),
        _step("step_2", "B", "FILE_WRITE", resources=["file:b.py"]),
    ]

    counter, _events = _run_steps(orchestrator, steps)

    assert counter["peak"] == 2
    assert all(step.status == StepStatus.COMPLETED for step in steps)


def test_undeclared_write_steps_fall_back_to_workspace(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch)
    steps = [
        _step("step_1", "A", "COMMAND"),
        _step("step_2", "B", "COMMAND"),
    ]

    counter, _events = _run_steps(orchestrator, steps)

    assert counter["peak"] == 1


def test_read_only_steps_without_resources_stay_parallel(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch)
    steps = [
        _step("step_1", "A", "ANALYSIS"),
        _step("step_2", "B", "FILE_READ"),
    ]

    counter, _events = _run_steps(orchestrator, steps)

    assert counter["peak"] == 2


def test_plan_mode_steps_default_to_workspace(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch)
    steps = [
        _step("step_1", "nested refactor", "ANALYSIS", mode="plan"),
        _step("step_2", "write docs", "FILE_WRITE", resources=["file:README.md"]),
    ]

    counter, _events = _run_steps(orchestrator, steps)

    assert steps[0].effective_resources() == {"workspace"}
    assert counter["peak"] == 1


def test_parallel_cap_is_respected(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, monkeypatch, max_parallel=1)
    steps = [
        _step("step_1", "A", "ANALYSIS"),
        _step("step_2", "B", "ANALYSIS"),
    ]

    counter, _events = _run_steps(orchestrator, steps)

    assert counter["peak"] == 1


@pytest.mark.parametrize("conflict", [False, True])
def test_dynamic_scheduler_rechecks_resources_while_another_step_is_running(
    tmp_path, monkeypatch, conflict
):
    orchestrator = _orchestrator(tmp_path, monkeypatch)
    steps = [
        _step("slow", "Slow", "FILE_WRITE", resources=["dir:src"]),
        _step("fast", "Fast", "ANALYSIS"),
        _step(
            "next",
            "Next",
            "FILE_WRITE",
            resources=["file:src/app.py" if conflict else "file:docs.md"],
        ),
    ]
    steps[-1].dependencies = ["fast"]

    async def run():
        release_slow = asyncio.Event()
        slow_started = asyncio.Event()
        slow_finished = asyncio.Event()
        next_started = asyncio.Event()
        next_waiting = asyncio.Event()
        initial_progress = asyncio.Event()

        async def execute(step, all_steps, original_task, worker, reviewer):  # noqa: ARG001
            orchestrator._update_step(all_steps, step.id, step.started())
            if step.id == "slow":
                slow_started.set()
                await release_slow.wait()
                slow_finished.set()
            elif step.id == "fast":
                await slow_started.wait()
                await initial_progress.wait()
            else:
                assert slow_finished.is_set() == conflict
                next_started.set()
            orchestrator._update_step(all_steps, step.id, step.with_result("ok"))

        async def consume():
            async for event in orchestrator._execute_steps(steps, original_task="Check order"):
                if "slow, fast" in event["text"]:
                    initial_progress.set()
                if "Waiting for conflicting resources: next" in event["text"]:
                    next_waiting.set()

        monkeypatch.setattr(orchestrator, "_run_step", execute)
        runner = asyncio.create_task(consume())
        try:
            await asyncio.wait_for((next_waiting if conflict else next_started).wait(), timeout=2)
            assert not slow_finished.is_set()
            if conflict:
                assert not next_started.is_set()
            release_slow.set()
            await asyncio.wait_for(runner, timeout=2)
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)

    asyncio.run(run())
    assert all(step.status == StepStatus.COMPLETED for step in steps)


@pytest.mark.parametrize("cancel", [False, True])
def test_stopping_the_scheduler_cleans_up_all_active_workers(tmp_path, monkeypatch, cancel):
    orchestrator = _orchestrator(tmp_path, monkeypatch)
    steps = [_step("a", "A", "ANALYSIS"), _step("b", "B", "ANALYSIS")]
    worker_queues = []
    real_run = orchestrator._run_step_with_worker_queue

    async def run():
        started = asyncio.Event()
        cleaned = set()

        async def observe_queue(step, all_steps, original_task, queue):
            worker_queues.append(queue)
            await real_run(step, all_steps, original_task, queue)

        async def execute(step, all_steps, original_task, worker, reviewer):  # noqa: ARG001
            worker.skill_context_buffer.push(step.id, "Clear this on exit")
            if len(worker_queues) == 2:
                started.set()
            try:
                await asyncio.Future()
            finally:
                cleaned.add(step.id)

        monkeypatch.setattr(orchestrator, "_run_step", execute)
        monkeypatch.setattr(orchestrator, "_run_step_with_worker_queue", observe_queue)
        events = orchestrator._execute_steps(steps, original_task="Check cancellation")
        try:
            await anext(events)
            await asyncio.wait_for(started.wait(), timeout=2)
            if cancel:
                waiting = asyncio.create_task(anext(events))
                await asyncio.sleep(0)  # Enter the scheduler's wait for an active step.
                waiting.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await waiting
        finally:
            await events.aclose()

        assert cleaned == {"a", "b"}
        assert worker_queues[0].qsize() == 2
        assert all(worker.skill_context_buffer.is_empty() for worker in orchestrator.workers)

    asyncio.run(run())
