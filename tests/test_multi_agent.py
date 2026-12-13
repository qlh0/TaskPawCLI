from __future__ import annotations

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock

import pytest
from typer.testing import CliRunner

from taskpaw.agent.orchestrator import (
    AgentMessage,
    AgentMessageType,
    AgentOrchestrator,
    AgentRole,
    ExecutionStep,
    StepStatus,
    SubAgent,
)
from taskpaw.agent.team_protocol import ReviewStatus, WorkerStatus
from taskpaw.config import load_config
from taskpaw.entrypoints.cli import app
from taskpaw.plan import PlanDecision
from taskpaw.tools import ToolRegistry, get_builtin_tools
from taskpaw.types import Message, Usage
from taskpaw.web.transport import WebResponse

CRITERION = "Report the observation"
APPROVED = '{"approved":true,"summary":"Meets the criterion","issues":[]}'
REJECTED = '{"approved":false,"summary":"Incomplete","issues":["Missing verification"]}'


def _delivery(summary="Verified", *, status="completed", criterion=CRITERION):
    return json.dumps(
        {
            "status": status,
            "summary": summary,
            "changed_files": [],
            "tests": [],
            "known_issues": [] if status == "completed" else ["Environment unavailable"],
            "criteria_evidence": [{"criterion": criterion, "evidence": "Observed the behavior"}],
        }
    )


def test_orchestrator_parses_steps_and_review_output(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())

    steps = orchestrator.parse_plan(
        """
        {"steps": [
          {"id": "a", "description": "A", "type": "ANALYSIS", "dependencies": [],
           "acceptance_criteria": ["Observe A"]},
          {"id": "b", "description": "B", "type": "COMMAND", "dependencies": ["a"],
           "acceptance_criteria": ["Observe B"]}
        ]}
        """
    )

    assert [step.id for step in steps] == ["step_1", "step_2"]
    assert steps[1].dependencies == ["step_1"]
    assert steps[1].acceptance_criteria == ["Observe B"]
    assert orchestrator.parse_review_approval(APPROVED)
    assert not orchestrator.parse_review_approval("执行结果未通过审查")
    assert "缺少验证" in orchestrator.parse_review_issues(
        '{"approved": false, "summary": "未满足标准", "issues": ["缺少验证"]}'
    )


def test_orchestrator_resolves_forward_references(tmp_path):
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    steps = orchestrator.parse_plan(
        json.dumps(
            {
                "steps": [
                    {
                        "id": "verify",
                        "dependencies": ["read", "inspect"],
                        "acceptance_criteria": ["Verify"],
                    },
                    {"id": "read", "dependencies": ["inspect"], "acceptance_criteria": ["Read"]},
                    {"id": "inspect", "acceptance_criteria": ["Inspect"]},
                ]
            }
        )
    )

    assert [step.dependencies for step in steps] == [["step_2", "step_3"], ["step_3"], []]
    assert orchestrator.get_executable_steps(steps) == [steps[2]]


@pytest.mark.parametrize(
    ("nodes", "message"),
    [
        ([{"id": "a", "dependencies": ["missing"]}], "step 'a' has unknown dependency 'missing'"),
        ([{"id": "a", "dependencies": ["step_1"]}], "step 'a' has unknown dependency 'step_1'"),
        ([{"id": "a", "dependencies": ["a"]}], "cyclic dependency: a -> a"),
        (
            [
                {"id": "a", "dependencies": ["b"]},
                {"id": "b", "dependencies": ["c"]},
                {"id": "c", "dependencies": ["a"]},
            ],
            "cyclic dependency: a -> b -> c -> a",
        ),
        ([{"id": "a"}, {"id": "a"}], "duplicate step ID: 'a'"),
        ([{"id": "a", "dependencies": "missing"}], "dependencies for step 'a' must be a list"),
    ],
)
def test_orchestrator_rejects_invalid_dependencies_before_scheduling(
    tmp_path, monkeypatch, nodes, message
):
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    monkeypatch.setattr("taskpaw.agent.orchestrator.SnapshotService.create", lambda *_: None)
    plan_json = json.dumps(
        {
            "steps": [
                dict(node, acceptance_criteria=[CRITERION])
                for node in [*nodes, {"id": "independent"}]
            ]
        }
    )
    monkeypatch.setattr(
        orchestrator.planner,
        "execute",
        AsyncMock(return_value=AgentMessage.result("planner", AgentRole.PLANNER, plan_json)),
    )
    execute_steps = AsyncMock(return_value=[])
    monkeypatch.setattr(orchestrator, "_execute_steps", execute_steps)

    async def run():
        return [event async for event in orchestrator.run("Run the plan")]

    events = asyncio.run(run())

    assert [event["type"] for event in events] == ["text_delta", "error"]
    assert isinstance(events[-1]["error"], ValueError)
    assert str(events[-1]["error"]) == message
    execute_steps.assert_not_called()


def test_orchestrator_runs_independent_workers_in_parallel(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    client = ParallelTeamClient()
    orchestrator = _orchestrator(tmp_path, client)

    async def run():
        text = ""
        done = None
        async for event in orchestrator.run("并行完成 A 和 B"):
            if event.get("type") == "text_delta":
                text += str(event.get("text") or "")
            elif event.get("type") == "done":
                done = event
            elif event.get("type") == "error":
                raise event["error"]
        return text, done

    result, done = asyncio.run(run())

    assert "Multi-Agent task completed" in result
    assert "Task A result" in result
    assert "Task B result" in result
    assert client.peak_concurrency == 2
    assert done is not None
    assert done["total_turns"] == 5


def test_parallel_review_retry_is_isolated_and_returns_workers(tmp_path, monkeypatch):
    client = ParallelTeamClient(retry_first_review=True)
    orchestrator = _orchestrator(tmp_path, client)
    monkeypatch.setattr("taskpaw.agent.orchestrator.SnapshotService.create", lambda *_: None)

    async def run():
        return [event async for event in orchestrator.run("Inspect A and B")]

    events = asyncio.run(run())

    assert "Multi-Agent task completed" in "".join(event.get("text", "") for event in events)
    assert client.peak_concurrency == 2
    assert client.review_calls == {"A": 2, "B": 1}
    assert events[-1]["total_turns"] == 6
    assert all(
        not worker.history and worker.skill_context_buffer.is_empty()
        for worker in orchestrator.workers
    )


def test_completed_review_unlocks_a_dependent_while_another_step_runs(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    steps = [
        ExecutionStep("slow", "Slow", "ANALYSIS", [], acceptance_criteria=[CRITERION]),
        ExecutionStep("fast", "Fast", "ANALYSIS", [], acceptance_criteria=[CRITERION]),
        ExecutionStep("next", "Next", "ANALYSIS", ["fast"], acceptance_criteria=[CRITERION]),
    ]

    async def run():
        slow_started = asyncio.Event()
        release_slow = asyncio.Event()
        review_started = asyncio.Event()
        approve_fast = asyncio.Event()
        next_started = asyncio.Event()

        async def execute(self, task, context, *, mode):  # noqa: ARG001
            contract = json.loads(task.content.split("\n", 1)[1])
            step = contract["step"]
            if step == "Slow":
                slow_started.set()
                await release_slow.wait()
            elif step == "Next":
                assert contract["completed_dependencies"] == [
                    {"id": "fast", "description": "Fast", "result": "Fast"}
                ]
                assert steps[0].status == StepStatus.RUNNING
                next_started.set()
            return AgentMessage.result("w", AgentRole.WORKER, _delivery(step))

        async def review(self, contract, delivery, *, retry_note):  # noqa: ARG001
            if json.loads(contract)["step"] == "Fast":
                review_started.set()
                await approve_fast.wait()
            return AgentMessage.result("r", AgentRole.REVIEWER, APPROVED)

        async def consume():
            return [
                event
                async for event in orchestrator._execute_steps(steps, original_task="Original")
            ]

        monkeypatch.setattr(SubAgent, "execute", execute)
        monkeypatch.setattr(SubAgent, "review", review)
        runner = asyncio.create_task(consume())
        try:
            await asyncio.wait_for(review_started.wait(), timeout=2)
            await asyncio.wait_for(slow_started.wait(), timeout=2)
            assert steps[1].status == StepStatus.RUNNING
            assert steps[2].status == StepStatus.PENDING
            assert not next_started.is_set()
            approve_fast.set()
            await asyncio.wait_for(next_started.wait(), timeout=2)
            release_slow.set()
            await asyncio.wait_for(runner, timeout=2)
        finally:
            runner.cancel()
            await asyncio.gather(runner, return_exceptions=True)

    asyncio.run(run())
    assert all(step.status == StepStatus.COMPLETED for step in steps)


def test_team_single_prompt_json_cli_accepts_a_reviewed_delivery(tmp_path, monkeypatch):
    monkeypatch.setattr("taskpaw.entrypoints.cli.create_llm_client", lambda _: ParallelTeamClient())
    monkeypatch.setattr("taskpaw.agent.orchestrator.SnapshotService.create", lambda *_: None)
    config = load_config(project_root=tmp_path)
    config.llm.api_key = "fake-test-key"
    config.features.mcp = False
    monkeypatch.setattr("taskpaw.entrypoints.cli.load_config", lambda **_: config)

    result = CliRunner().invoke(
        app, ["--cwd", str(tmp_path), "--mode", "team", "-p", "Inspect A and B", "--json"]
    )

    assert result.exit_code == 0, result.output
    payload = json.loads(result.output)
    assert payload["mode"] == "team"
    assert payload["turns"] == 5
    assert "Multi-Agent task completed." in payload["text"]


def test_orchestrator_parses_nested_plan_worker_mode(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())

    steps = orchestrator.parse_plan(
        '{"steps":[{"id":"a","description":"complex","type":"ANALYSIS",'
        '"mode":"plan","dependencies":[],"acceptance_criteria":["Describe result"]}]}'
    )

    assert steps[0].mode == "plan"
    assert (
        orchestrator.workers[0].skill_context_buffer
        is not orchestrator.workers[1].skill_context_buffer
    )


def test_subagent_can_delegate_its_task_to_plan_execute(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    config = load_config(project_root=tmp_path)
    registry = ToolRegistry()

    class FormattingClient(FakeTeamClient):
        async def chat(self, messages, tools, *, system_prompt):
            assert tools == []
            assert len(messages) == 1
            assert '"result": "Nested execution result"' in messages[0].content
            assert "actual test output" in messages[0].content
            assert "nested progress spam" not in messages[0].content
            assert CRITERION in messages[0].content
            assert "Never invent" in system_prompt
            yield {"type": "text_delta", "text": _delivery("nested plan completed")}
            yield {"type": "usage", "usage": {"input_tokens": 4, "output_tokens": 1}}
            yield {"type": "message_end", "stop_reason": "end_turn"}

    worker = SubAgent(
        name="worker-plan",
        role=AgentRole.WORKER,
        llm_client=FormattingClient(),
        tool_registry=registry,
        config=config,
        cwd=str(tmp_path),
    )

    async def fake_plan_run(self, message):  # noqa: ARG001
        yield {"type": "text_delta", "text": "nested progress spam"}
        yield {"type": "usage", "usage": {"input_tokens": 10, "output_tokens": 5}}
        yield {
            "type": "tool_result",
            "task_id": "task_1",
            "name": "test",
            "result": "actual test output",
        }
        yield {
            "type": "done",
            "usage": {"input_tokens": 10, "output_tokens": 5},
            "total_tokens": 15,
            "total_turns": 3,
            "stop_reason": "end_turn",
            "plan_status": "COMPLETED",
            "plan_tasks": [
                {"id": "task_1", "status": "COMPLETED", "result": "Nested execution result"}
            ],
        }

    monkeypatch.setattr("taskpaw.agent.plan_execute.PlanExecuteAgent.run", fake_plan_run)

    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    reviewer = orchestrator._subagent("reviewer-test", AgentRole.REVIEWER)
    monkeypatch.setattr(
        reviewer,
        "review",
        AsyncMock(return_value=AgentMessage.result("reviewer", AgentRole.REVIEWER, APPROVED)),
    )
    steps = [
        ExecutionStep(
            "step_1", "complex task", "ANALYSIS", [], mode="plan", acceptance_criteria=[CRITERION]
        )
    ]
    worker.history = [Message(role="assistant", content="history from another delivery")]

    asyncio.run(orchestrator._run_step(steps[0], steps, "Original goal", worker, reviewer))

    assert steps[0].status == StepStatus.COMPLETED
    assert steps[0].result == "nested plan completed"
    reviewer.review.assert_awaited_once()
    assert orchestrator.total_usage.total_tokens == 20
    assert orchestrator.total_turns == 4


def test_subagent_plan_depth_is_bounded(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    worker = SubAgent(
        name="worker-plan",
        role=AgentRole.WORKER,
        llm_client=FakeTeamClient(),
        tool_registry=ToolRegistry(),
        config=load_config(project_root=tmp_path),
        cwd=str(tmp_path),
        max_plan_depth=1,
    )

    result = asyncio.run(
        worker.execute(AgentMessage.task("test", "recursive task"), mode="plan", plan_depth=1)
    )

    assert result.type == AgentMessageType.ERROR
    assert "depth limit" in result.content


def test_reviewer_rejection_after_retry_marks_step_failed(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    orchestrator.max_retries_per_step = 1
    steps = [ExecutionStep("step_1", "implement", "ANALYSIS", [], acceptance_criteria=[CRITERION])]

    class Worker:
        async def execute(self, task, context, *, mode):  # noqa: ARG002
            return AgentMessage.result("worker", AgentRole.WORKER, _delivery())

    class Reviewer:
        async def review(self, contract, delivery, *, retry_note=""):  # noqa: ARG002
            return AgentMessage.result("reviewer", AgentRole.REVIEWER, REJECTED)

        def clear_history(self):
            return None

    asyncio.run(orchestrator._run_step(steps[0], steps, "original goal", Worker(), Reviewer()))

    assert steps[0].status == StepStatus.FAILED
    assert "Missing verification" in steps[0].result


@pytest.mark.parametrize(
    "fields",
    [
        {},
        {"acceptance_criteria": []},
        {"acceptance_criteria": [" "]},
        {"acceptance_criteria": "verify"},
        {"acceptance_criteria": [4]},
    ],
)
def test_invalid_criteria_reject_plan_before_worker_start(tmp_path, monkeypatch, fields):
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    monkeypatch.setattr("taskpaw.agent.orchestrator.SnapshotService.create", lambda *_: None)
    planner_result = json.dumps({"tasks": [{"id": "external-id", **fields}]})
    orchestrator.planner.execute = AsyncMock(
        return_value=AgentMessage.result("planner", AgentRole.PLANNER, planner_result)
    )
    orchestrator._execute_steps = AsyncMock()

    async def run():
        return [event async for event in orchestrator.run("Original task")]

    events = asyncio.run(run())
    assert [event["type"] for event in events] == ["text_delta", "error"]
    assert isinstance(events[-1]["error"], ValueError)
    assert "step 'external-id' acceptance_criteria" in str(events[-1]["error"])
    orchestrator._execute_steps.assert_not_called()


def test_error_message_cannot_supply_a_review_verdict(tmp_path):
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    reply = AgentMessage.error("reviewer", AgentRole.REVIEWER, APPROVED)
    assert orchestrator._review_verdict(reply).status == ReviewStatus.ERROR


@pytest.mark.parametrize(
    ("deliveries", "reviews", "worker_calls", "review_calls", "expected"),
    [
        (["valid"], ["bad JSON", APPROVED], 1, 2, "accepted"),
        (["valid"], ["exception", "error-event"], 1, 2, "review_error"),
        (["valid"], ["error-event", "error-event"], 1, 2, "review_error"),
        (["valid", "valid"], [REJECTED, APPROVED], 2, 2, "accepted"),
        (["valid"] * 3, [REJECTED] * 3, 3, 3, "review_rejected"),
        (["valid"] * 3, ["bad JSON", REJECTED] * 3, 3, 6, "review_rejected"),
        (["exception"], [], 1, 0, "worker_error"),
        (["error-event"], [], 1, 0, "worker_error"),
        (["failed"], [], 1, 0, "worker_error"),
        (["blocked"], [], 1, 0, "worker_blocked"),
        (["bad JSON", "valid"], [APPROVED], 2, 1, "accepted"),
        (["bad JSON"] * 3, [], 3, 0, "worker_invalid"),
        (["valid", "exception", "valid"], [REJECTED, APPROVED], 3, 2, "accepted"),
        (["valid", "failed", "valid"], [REJECTED, APPROVED], 3, 2, "accepted"),
    ],
)
def test_team_retry_budgets_and_accounting(
    tmp_path, monkeypatch, deliveries, reviews, worker_calls, review_calls, expected
):
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    worker = orchestrator.workers[0]
    reviewer = orchestrator._subagent("reviewer-test", AgentRole.REVIEWER)
    criterion = "Criterion that must be preserved: " + "x" * 550
    steps = [
        ExecutionStep("step_1", "Prepare evidence", "ANALYSIS", [], acceptance_criteria=[criterion])
    ]
    worker_usage = Usage(input_tokens=2)
    reviewer_usage = Usage(output_tokens=3)

    def worker_reply(task, feedback, *, mode):
        assert mode == "react"
        index = worker.execute.call_count - 1
        assert not worker.history if index == 0 else worker.history
        worker.history.append(Message(role="user", content=task.content))
        item = deliveries[index]
        if index and deliveries[index - 1] == "bad JSON":
            assert "delivery format" in feedback
        if "Missing verification" in feedback:
            assert REJECTED in reviews
        if item == "exception":
            raise RuntimeError("Worker transport error")
        if item == "error-event":
            return AgentMessage.error(
                "worker", AgentRole.WORKER, "transport error", worker_usage, 1
            )
        content = {
            "valid": _delivery(f"delivery {index + 1}", criterion=criterion),
            "failed": _delivery(status="failed", criterion=criterion),
            "blocked": _delivery(status="blocked", criterion=criterion),
        }.get(item, item)
        return AgentMessage.result("worker", AgentRole.WORKER, content, worker_usage, 1)

    def reviewer_reply(contract, delivery, *, retry_note):
        assert not reviewer.history
        reviewer.history.append(Message(role="assistant", content="last review"))
        assert not retry_note or len(reviewer.review.call_args_list) >= 2
        assert json.loads(contract) == {
            "original_task": "The full original request",
            "step": "Prepare evidence",
            "acceptance_criteria": [criterion],
            "completed_dependencies": [],
        }
        assert json.loads(delivery)["criteria_evidence"][0]["criterion"] == criterion
        item = reviews[reviewer.review.call_count - 1]
        if item == "exception":
            raise RuntimeError("Reviewer transport error")
        if item == "error-event":
            return AgentMessage.error("reviewer", AgentRole.REVIEWER, APPROVED, reviewer_usage, 1)
        return AgentMessage.result("reviewer", AgentRole.REVIEWER, item, reviewer_usage, 1)

    monkeypatch.setattr(worker, "execute", AsyncMock(side_effect=worker_reply))
    monkeypatch.setattr(reviewer, "review", AsyncMock(side_effect=reviewer_reply))
    asyncio.run(
        orchestrator._run_step(steps[0], steps, "The full original request", worker, reviewer)
    )

    assert worker.execute.await_count == worker_calls
    assert reviewer.review.await_count == review_calls
    assert not reviewer.history
    assert all(
        json.loads(call.args[0].content.split("\n", 1)[1])["acceptance_criteria"] == [criterion]
        for call in worker.execute.await_args_list
    )
    for index, call in enumerate(reviewer.review.await_args_list):
        if call.kwargs["retry_note"]:
            assert call.args == reviewer.review.await_args_list[index - 1].args
    if REJECTED in reviews and worker_calls > 1:
        assert "Missing verification" in worker.execute.await_args_list[1].args[1]
    worker_count = worker_calls - deliveries.count("exception")
    reviewer_count = review_calls - reviews.count("exception")
    assert orchestrator.total_usage == Usage(
        input_tokens=2 * worker_count, output_tokens=3 * reviewer_count
    )
    assert orchestrator.total_turns == worker_count + reviewer_count
    if expected == "accepted":
        assert steps[0].status == StepStatus.COMPLETED
        assert steps[0].accepted_delivery.summary == f"delivery {worker_calls}"
    else:
        assert steps[0].status == StepStatus.FAILED
        assert steps[0].result.startswith(expected + ":")
        assert steps[0].accepted_delivery is None


def test_team_zero_budgets_attempt_each_role_once(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    orchestrator.max_retries_per_step = 0
    orchestrator.max_reviewer_retries = 0
    worker = orchestrator.workers[0]
    reviewer = orchestrator._subagent("reviewer-test", AgentRole.REVIEWER)
    monkeypatch.setattr(
        worker,
        "execute",
        AsyncMock(return_value=AgentMessage.result("w", AgentRole.WORKER, _delivery())),
    )
    monkeypatch.setattr(
        reviewer,
        "review",
        AsyncMock(return_value=AgentMessage.result("r", AgentRole.REVIEWER, "invalid")),
    )
    steps = [ExecutionStep("step_1", "Run", "ANALYSIS", [], acceptance_criteria=[CRITERION])]

    asyncio.run(orchestrator._run_step(steps[0], steps, "Original", worker, reviewer))

    worker.execute.assert_awaited_once()
    reviewer.review.assert_awaited_once()
    assert steps[0].result.startswith("review_error:")


def test_team_requires_criteria_even_for_a_directly_constructed_step(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    worker = orchestrator.workers[0]
    monkeypatch.setattr(worker, "execute", AsyncMock())
    steps = [ExecutionStep("step_1", "Run", "ANALYSIS", [])]

    async def run():
        return [
            event async for event in orchestrator._execute_steps(steps, original_task="Original")
        ]

    asyncio.run(run())
    worker.execute.assert_not_called()
    assert steps[0].status == StepStatus.FAILED
    assert "acceptance_criteria" in steps[0].result


@pytest.mark.parametrize(
    ("last_text", "last_stop", "last_tool", "expected"),
    [
        (_delivery("final"), "end_turn", False, "final"),
        ("ordinary text", "end_turn", False, "worker_invalid"),
        ("", "end_turn", False, "worker_invalid"),
        (_delivery("truncated"), "max_tokens", False, "worker_invalid"),
        (_delivery("truncated"), "length", False, "worker_invalid"),
        (_delivery("incomplete"), None, False, "worker_invalid"),
        (_delivery("still requests tools"), "tool_use", True, "worker_invalid"),
        (_delivery("transport interrupted"), "error", False, "worker_error"),
    ],
)
def test_react_worker_only_submits_complete_final_reply(
    tmp_path, monkeypatch, last_text, last_stop, last_tool, expected
):
    tool_call = {
        "type": "tool_call_delta",
        "tool_call": {
            "id": "read",
            "function": {"name": "read_file", "arguments": '{"path":"note.txt"}'},
        },
    }
    earlier_json = _delivery("early text")
    tool_json = _delivery("tool output")
    old_json = _delivery("prior attempt")
    original_task = "Explain the literal @image:example.png marker"
    (tmp_path / "note.txt").write_text(tool_json, encoding="utf-8")

    class MultiturnClient(FakeTeamClient):
        async def chat(self, messages, tools, *, system_prompt):  # noqa: ARG002
            assert any(message.content == old_json for message in messages)
            yield {"type": "usage", "usage": {"input_tokens": 5}}
            if tools:
                contract = json.loads(messages[-1].content.split("\n", 1)[1])
                assert contract["original_task"] == original_task
                yield {"type": "text_delta", "text": earlier_json}
                yield tool_call
                yield {"type": "message_end", "stop_reason": "tool_use"}
                return
            assert any(
                message.role == "tool" and tool_json in json.loads(message.content)["content"]
                for message in messages
            )
            yield {"type": "text_delta", "text": last_text}
            if last_tool:
                yield tool_call
            if last_stop == "error":
                yield {"type": "error", "error": RuntimeError("Stream interrupted")}
            elif last_stop:
                yield {"type": "message_end", "stop_reason": last_stop}

    orchestrator = _orchestrator(tmp_path, MultiturnClient())
    orchestrator.config.features.context_compression = False
    orchestrator.config.loop.max_run_tokens = 1  # Forces a guard wrap-up after the tool result.
    orchestrator.max_retries_per_step = 0
    worker = orchestrator.workers[0]
    worker.history = [Message(role="assistant", content=old_json)]
    reviewer = orchestrator._subagent("reviewer-test", AgentRole.REVIEWER)
    monkeypatch.setattr(
        reviewer,
        "review",
        AsyncMock(return_value=AgentMessage.result("r", AgentRole.REVIEWER, APPROVED)),
    )
    steps = [ExecutionStep("step_1", "Inspect", "ANALYSIS", [], acceptance_criteria=[CRITERION])]

    asyncio.run(orchestrator._run_step(steps[0], steps, original_task, worker, reviewer))

    assert orchestrator.total_usage.input_tokens == 10
    assert orchestrator.total_turns == 2
    if expected == "final":
        assert steps[0].status == StepStatus.COMPLETED
        assert steps[0].result == "final"
        reviewer.review.assert_awaited_once()
        assert json.loads(reviewer.review.call_args.args[1])["summary"] == "final"
        assert [message.role for message in worker.history].count("assistant") == 3
    else:
        assert steps[0].status == StepStatus.FAILED
        assert steps[0].result.startswith(expected + ":")
        reviewer.review.assert_not_called()
        if last_stop == "error":
            assert any(message.role == "tool" for message in worker.history)


def test_react_worker_disallows_missing_done_even_with_valid_deltas(tmp_path, monkeypatch):
    async def no_done(**kwargs):  # noqa: ARG001
        yield {"type": "text_delta", "text": _delivery()}
        yield {"type": "tool_result", "result": _delivery()}

    monkeypatch.setattr("taskpaw.agent.orchestrator.query", no_done)
    worker = _orchestrator(tmp_path, FakeTeamClient()).workers[0]
    result = asyncio.run(worker.execute(AgentMessage.task("test", "Inspect")))

    assert result.worker_status == WorkerStatus.INVALID


@pytest.mark.parametrize("finish", [None, "max_tokens", "tool_use", "unexpected_tool"])
def test_reviewer_requires_a_normal_tool_free_end(tmp_path, finish):
    class InterruptedReviewer(FakeTeamClient):
        async def chat(self, messages, tools, *, system_prompt):  # noqa: ARG002
            assert tools == []
            yield {"type": "text_delta", "text": APPROVED}
            yield {"type": "usage", "usage": {"input_tokens": 15}}
            if finish == "unexpected_tool":
                yield {"type": "tool_call_delta", "tool_call": {"id": "unexpected"}}
                yield {"type": "message_end", "stop_reason": "end_turn"}
            elif finish:
                yield {"type": "message_end", "stop_reason": finish}

    orchestrator = _orchestrator(tmp_path, InterruptedReviewer())
    reviewer = orchestrator._subagent("reviewer-test", AgentRole.REVIEWER)
    reply = asyncio.run(reviewer.review("contract", "delivery"))

    assert orchestrator._review_verdict(reply).status == ReviewStatus.ERROR
    assert reply.usage.input_tokens == 15
    assert reply.turns == 1


@pytest.mark.parametrize(
    ("terminal", "expected"),
    [
        ({"type": "done", "stop_reason": "plan_failed"}, "worker_error"),
        ({"type": "done", "stop_reason": "plan_cancelled"}, "worker_blocked"),
        ({"type": "done", "stop_reason": "unknown"}, "worker_invalid"),
        ({"type": "done", "stop_reason": "end_turn", "plan_status": "COMPLETED"}, "worker_invalid"),
        ({"type": "error", "error": RuntimeError("Plan error")}, "worker_error"),
        (None, "worker_invalid"),
    ],
)
def test_nested_plan_failure_cannot_be_reinterpreted_by_model(
    tmp_path, monkeypatch, terminal, expected
):
    async def fake_plan_run(self, message):  # noqa: ARG001
        yield {"type": "text_delta", "text": _delivery()}
        yield {"type": "usage", "usage": {"output_tokens": 7}}
        if terminal:
            yield {**terminal, "usage": {"output_tokens": 7}, "total_turns": 2}

    monkeypatch.setattr("taskpaw.agent.plan_execute.PlanExecuteAgent.run", fake_plan_run)
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    orchestrator.max_retries_per_step = 0
    worker = orchestrator.workers[0]
    formatter = AsyncMock()
    monkeypatch.setattr(worker, "_execute_without_tools", formatter)
    reviewer = orchestrator._subagent("reviewer-test", AgentRole.REVIEWER)
    review = AsyncMock()
    monkeypatch.setattr(reviewer, "review", review)
    steps = [
        ExecutionStep("step_1", "Run", "ANALYSIS", [], mode="plan", acceptance_criteria=[CRITERION])
    ]

    asyncio.run(orchestrator._run_step(steps[0], steps, "Original", worker, reviewer))

    formatter.assert_not_called()
    review.assert_not_called()
    assert steps[0].status == StepStatus.FAILED
    assert steps[0].result.startswith(expected + ":")
    assert orchestrator.total_usage.output_tokens == 7
    assert orchestrator.total_turns == (2 if terminal else 0)


def test_nested_plan_honors_interactive_cancellation(tmp_path, monkeypatch):
    calls = []

    class NestedPlanClient(FakeTeamClient):
        async def chat(self, messages, tools, *, system_prompt):  # noqa: ARG002
            calls.append(messages[-1].content)
            yield {"type": "text_delta", "text": '{"tasks":[{"id":"a","description":"Inspect"}]}'}
            yield {"type": "message_end", "stop_reason": "end_turn"}

    monkeypatch.setattr("taskpaw.agent.plan_execute.SnapshotService.create", lambda *_: None)
    orchestrator = _orchestrator(tmp_path, NestedPlanClient())
    orchestrator.config.plan.require_approval = True
    orchestrator.config.plan.keep_history = False
    approval = AsyncMock(return_value=PlanDecision("cancel"))
    orchestrator.workers[0].plan_approval_callback = approval
    task = AgentMessage.task("test", "Plan and inspect multiple components to report results")
    result = asyncio.run(orchestrator.workers[0].execute(task, mode="plan"))

    approval.assert_awaited_once()
    assert result.worker_status == WorkerStatus.BLOCKED
    assert len(calls) == 1


@pytest.mark.parametrize("verifier_error", [False, True])
def test_team_runs_a_real_nested_plan_then_formats_and_reviews(
    tmp_path, monkeypatch, verifier_error
):
    phases = []

    class NestedTeamClient(FakeTeamClient):
        async def chat(self, messages, tools, *, system_prompt):
            body = messages[-1].content
            if "You are the Planner in a multi-agent workflow" in system_prompt:
                phases.append("team-planner")
                text = json.dumps(
                    {
                        "steps": [
                            {
                                "id": "report",
                                "description": "Produce a report",
                                "mode": "plan",
                                "acceptance_criteria": [CRITERION],
                            }
                        ]
                    }
                )
            elif "请为以下目标创建执行计划" in body:
                phases.append("nested-planner")
                text = '{"tasks":[{"id":"inspect","description":"Inspect","type":"ANALYSIS"}]}'
            elif "子任务验收器" in system_prompt:
                phases.append("nested-verifier")
                yield {"type": "usage", "usage": {"input_tokens": 4}}
                yield {"type": "error", "error": RuntimeError("Verifier request failed")}
                return
            elif "Nested Plan execution evidence:" in body:
                phases.append("formatter")
                assert tools == []
                assert "The application has no background worker" in body
                text = _delivery("Report ready")
            elif "Worker delivery:" in body:
                phases.append("reviewer")
                assert tools == []
                assert "Report ready" in body
                text = APPROVED
            else:
                phases.append("nested-task")
                assert CRITERION in body
                text = "The application has no background worker"
            yield {"type": "text_delta", "text": text}
            yield {"type": "usage", "usage": {"input_tokens": 4}}
            yield {"type": "message_end", "stop_reason": "end_turn"}

    monkeypatch.setattr("taskpaw.agent.orchestrator.SnapshotService.create", lambda *_: None)
    orchestrator = _orchestrator(tmp_path, NestedTeamClient())
    orchestrator.config.features.context_compression = False
    orchestrator.config.plan.verify_tasks = verifier_error
    orchestrator.config.plan.max_repairs = 0
    orchestrator.config.plan.keep_history = False

    async def run():
        return [event async for event in orchestrator.run("Inspect application configuration")]

    events = asyncio.run(run())

    report = "".join(event.get("text", "") for event in events)
    if verifier_error:
        assert phases == ["team-planner", "nested-planner", "nested-task", "nested-verifier"]
        assert "worker_error: Nested Plan failed" in report
    else:
        assert phases == ["team-planner", "nested-planner", "nested-task", "formatter", "reviewer"]
        assert "Multi-Agent task completed." in report
    assert events[-1]["total_tokens"] == len(phases) * 4
    assert events[-1]["total_turns"] == len(phases)


def test_failed_review_blocks_dependents_but_keeps_independent_steps(tmp_path, monkeypatch):
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    orchestrator.max_retries_per_step = 0
    steps = [
        ExecutionStep("upstream", "First", "ANALYSIS", [], acceptance_criteria=[CRITERION]),
        ExecutionStep(
            "dependent", "Depends", "ANALYSIS", ["upstream"], acceptance_criteria=[CRITERION]
        ),
        ExecutionStep("independent", "Other", "ANALYSIS", [], acceptance_criteria=[CRITERION]),
        ExecutionStep(
            "follow-up", "Use Other", "ANALYSIS", ["independent"], acceptance_criteria=[CRITERION]
        ),
    ]
    contexts = {}

    async def execute(self, task, context, *, mode):  # noqa: ARG001
        contract = json.loads(task.content.split("\n", 1)[1])
        contexts[contract["step"]] = contract
        return AgentMessage.result("w", AgentRole.WORKER, _delivery(contract["step"]))

    async def review(self, contract, delivery, *, retry_note):  # noqa: ARG001
        verdict = REJECTED if json.loads(contract)["step"] == "First" else APPROVED
        return AgentMessage.result("r", AgentRole.REVIEWER, verdict)

    monkeypatch.setattr(SubAgent, "execute", execute)
    monkeypatch.setattr(SubAgent, "review", review)

    async def run():
        return [
            event async for event in orchestrator._execute_steps(steps, original_task="Original")
        ]

    asyncio.run(run())

    assert [step.status for step in steps] == [
        StepStatus.FAILED,
        StepStatus.PENDING,
        StepStatus.COMPLETED,
        StepStatus.COMPLETED,
    ]
    assert contexts["Use Other"]["completed_dependencies"] == [
        {"id": "independent", "description": "Other", "result": "Other"}
    ]
    assert "Depends" not in contexts
    assert steps[0].accepted_delivery is None
    assert "Skipped in this run because dependencies did not complete: upstream" in (
        orchestrator.build_final_result(steps)
    )


@pytest.mark.parametrize("role", ["worker", "reviewer"])
def test_cancellation_propagates_and_clears_subagents(tmp_path, monkeypatch, role):
    orchestrator = _orchestrator(tmp_path, FakeTeamClient())
    steps = [ExecutionStep("step_1", "Run", "ANALYSIS", [], acceptance_criteria=[CRITERION])]
    worker = orchestrator.workers[0]
    reviewer = orchestrator._subagent("reviewer-test", AgentRole.REVIEWER)

    def begin(agent):
        agent.history.append(Message(role="user", content="uncommitted history"))
        agent.skill_context_buffer.push("pending skill", "clear this")

    async def execute(*args, **kwargs):  # noqa: ARG001
        begin(worker)
        if role == "worker":
            raise asyncio.CancelledError
        return AgentMessage.result("w", AgentRole.WORKER, _delivery())

    async def review(*args, **kwargs):  # noqa: ARG001
        begin(reviewer)
        raise asyncio.CancelledError

    monkeypatch.setattr(worker, "execute", execute)
    monkeypatch.setattr(reviewer, "review", review)
    monkeypatch.setattr(orchestrator, "_subagent", lambda *_: reviewer)

    async def run():
        queue = asyncio.Queue()
        queue.put_nowait(worker)
        with pytest.raises(asyncio.CancelledError):
            await orchestrator._run_step_with_worker_queue(steps[0], steps, "Original", queue)
        assert queue.get_nowait() is worker

    asyncio.run(run())
    assert not worker.history and worker.skill_context_buffer.is_empty()
    assert not reviewer.history and reviewer.skill_context_buffer.is_empty()


class FakeTeamClient:
    model_name = "fake-model"
    provider_name = "fake-provider"
    max_context_window = 1000

    async def chat(self, messages, tools, *, system_prompt):  # noqa: ARG002
        yield {"type": "text_delta", "text": "{}"}
        yield {"type": "message_end", "stop_reason": "end_turn"}


def test_team_carries_external_state_and_source_to_reviewer(tmp_path, monkeypatch):
    monkeypatch.setattr("taskpaw.agent.orchestrator.SnapshotService.create", lambda *_: None)
    request = AsyncMock(side_effect=lambda url, **_: WebResponse(url, "text/plain", "public fact"))
    monkeypatch.setattr("taskpaw.web.fetch.request_web", request)
    reviews = []

    class WebTeamClient(FakeTeamClient):
        max_context_window = 32_000

        async def chat(self, messages, tools, *, system_prompt):
            body = str(messages[-1].content)
            if "Create an execution plan" in body:
                text = json.dumps({"steps": [{
                    "id": "a", "description": "Check https://guessed.example/", "type": "ANALYSIS",
                    "acceptance_criteria": [CRITERION],
                }]})
            elif "Worker delivery:" in body:
                reviews.append(json.loads(body.split("Worker delivery:\n", 1)[1]))
                text = APPROVED
            elif messages[-1].role == "user":
                for index, url in enumerate(("https://guessed.example/", "https://example.com/")):
                    yield {"type": "tool_call_delta", "tool_call": {
                        "index": index, "id": f"web{index}", "function": {
                            "name": "web_fetch", "arguments": json.dumps({"url": url}),
                        },
                    }}
                yield {"type": "message_end", "stop_reason": "tool_use"}
                return
            else:
                codes = [json.loads(message.content).get("error_code") for message in messages
                         if message.role == "tool"]
                assert sorted(codes, key=str) == [None, "URL_NOT_AUTHORIZED"]
                text = _delivery("Verified public fact")
            yield {"type": "text_delta", "text": text}
            yield {"type": "message_end", "stop_reason": "end_turn"}

    orchestrator = _orchestrator(tmp_path, WebTeamClient())

    async def run():
        return [event async for event in orchestrator.run("Check https://example.com/")]

    events = asyncio.run(run())
    assert events[-1]["type"] == "done" and events[-1]["has_external_content"]
    assert reviews[0]["delivery"]["summary"] == "Verified public fact"
    assert reviews[0]["contains_external_content"] and len(reviews[0]["source_ids"]) == 1
    request.assert_awaited_once()


class ParallelTeamClient(FakeTeamClient):
    def __init__(self, *, retry_first_review=False):
        self.current_concurrency = 0
        self.peak_concurrency = 0
        self.ready = asyncio.Event()
        self.retry_first_review = retry_first_review
        self.review_calls: dict[str, int] = {}

    async def chat(self, messages, tools, *, system_prompt):  # noqa: ARG002
        body = _message_text(messages[-1].content)
        if "Worker delivery:" in body:
            assert tools == []
            assert len(messages) == 1
            step = "A" if "Task A result" in body else "B"
            self.review_calls[step] = self.review_calls.get(step, 0) + 1
            retry = self.retry_first_review and step == "A" and self.review_calls[step] == 1
            if self.review_calls[step] == 2:
                assert "Review retry:" in body
            yield {"type": "text_delta", "text": "invalid response" if retry else APPROVED}
            yield {"type": "message_end", "stop_reason": "end_turn"}
            return
        if "Create an execution plan" in body:
            yield {
                "type": "text_delta",
                "text": json.dumps(
                    {
                        "steps": [
                            {
                                "id": step,
                                "description": f"Task {step.upper()}",
                                "type": "ANALYSIS",
                                "acceptance_criteria": [CRITERION],
                            }
                            for step in ("a", "b")
                        ]
                    }
                ),
            }
            yield {"type": "message_end", "stop_reason": "end_turn"}
            return
        if "Task A" in body or "Task B" in body:
            self.current_concurrency += 1
            self.peak_concurrency = max(self.peak_concurrency, self.current_concurrency)
            if self.current_concurrency == 2:
                self.ready.set()
            await asyncio.wait_for(self.ready.wait(), timeout=2)
            self.current_concurrency -= 1
            text = "Task A result" if "Task A" in body else "Task B result"
            yield {"type": "text_delta", "text": _delivery(text)}
            yield {"type": "message_end", "stop_reason": "end_turn"}
            return
        yield {"type": "text_delta", "text": "fallback"}
        yield {"type": "message_end", "stop_reason": "end_turn"}


def _orchestrator(tmp_path, client):
    registry = ToolRegistry()
    registry.register_all(get_builtin_tools())
    config = load_config(project_root=tmp_path)
    config.policy.hitl_mode = "never"
    return AgentOrchestrator(
        llm_client=client,
        tool_registry=registry,
        config=config,
        cwd=str(tmp_path),
    )


def _message_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return str(content)
