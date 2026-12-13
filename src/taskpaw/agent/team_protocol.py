from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from enum import StrEnum
from typing import Any


class ReviewStatus(StrEnum):
    APPROVED = "approved"
    REJECTED = "rejected"
    INVALID = "invalid"
    ERROR = "error"


@dataclass(frozen=True, slots=True)
class TeamReviewVerdict:
    status: ReviewStatus
    summary: str = ""
    issues: tuple[str, ...] = ()
    error: str = ""


class WorkerStatus(StrEnum):
    COMPLETED = "completed"
    BLOCKED = "blocked"
    FAILED = "failed"
    INVALID = "invalid"


@dataclass(frozen=True, slots=True)
class CriterionEvidence:
    criterion: str
    evidence: str


@dataclass(frozen=True, slots=True)
class TeamWorkerResult:
    status: WorkerStatus
    summary: str = ""
    changed_files: tuple[str, ...] = ()
    tests: tuple[str, ...] = ()
    known_issues: tuple[str, ...] = ()
    criteria_evidence: tuple[CriterionEvidence, ...] = ()
    error: str = ""

    def to_json(self) -> str:
        data = asdict(self)
        del data["error"]
        return json.dumps(data, ensure_ascii=False)


def parse_review(content: str) -> TeamReviewVerdict:
    try:
        data = _strict_object(content, {"approved", "summary", "issues"})
        approved = data["approved"]
        if not isinstance(approved, bool):
            raise ValueError("approved must be a boolean")
        summary = _text(data["summary"], "summary")
        issues = text_list(data["issues"], "issues")
        if approved and issues:
            raise ValueError("issues must be empty for an approval")
        if not approved and not issues:
            raise ValueError("issues must list at least one issue for a rejection")
    except ValueError as exc:
        return TeamReviewVerdict(ReviewStatus.INVALID, error=str(exc))
    status = ReviewStatus.APPROVED if approved else ReviewStatus.REJECTED
    return TeamReviewVerdict(status, summary, issues)


def parse_worker_delivery(content: str, criteria: tuple[str, ...]) -> TeamWorkerResult:
    try:
        data = _strict_object(
            content,
            {"status", "summary", "changed_files", "tests", "known_issues", "criteria_evidence"},
        )
        if data["status"] not in ("completed", "blocked", "failed"):
            raise ValueError("status must be completed, blocked or failed")
        status = WorkerStatus(data["status"])
        summary = _text(data["summary"], "summary")
        changed_files = text_list(data["changed_files"], "changed_files")
        tests = text_list(data["tests"], "tests")
        issues = text_list(data["known_issues"], "known_issues")
        if status != WorkerStatus.COMPLETED and not issues:
            raise ValueError("known_issues must contain a reason for blocked or failed delivery")
        evidence = _criteria_evidence(data["criteria_evidence"], criteria)
        if status == WorkerStatus.COMPLETED:
            covered = {item.criterion for item in evidence}
            missing = [
                index for index, criterion in enumerate(criteria) if criterion not in covered
            ]
            if missing:
                raise ValueError(
                    f"criteria_evidence is missing acceptance_criteria indices {missing}"
                )
    except ValueError as exc:
        return TeamWorkerResult(WorkerStatus.INVALID, error=str(exc))
    return TeamWorkerResult(status, summary, changed_files, tests, issues, evidence)


def text_list(value: Any, path: str) -> tuple[str, ...]:
    if not isinstance(value, list):
        raise ValueError(f"{path} must be an array of non-blank strings")
    return tuple(_text(item, f"{path}[{index}]") for index, item in enumerate(value))


def _criteria_evidence(value: Any, criteria: tuple[str, ...]) -> tuple[CriterionEvidence, ...]:
    if not isinstance(value, list):
        raise ValueError("criteria_evidence must be an array of objects")
    evidence: list[CriterionEvidence] = []
    seen: set[str] = set()
    for index, item in enumerate(value):
        path = f"criteria_evidence[{index}]"
        _check_fields(item, {"criterion", "evidence"}, path)
        criterion = _text(item["criterion"], f"{path}.criterion")
        detail = _text(item["evidence"], f"{path}.evidence")
        if criterion not in criteria:
            raise ValueError(f"{path}.criterion must match an acceptance criterion exactly")
        if criterion in seen:
            raise ValueError(f"{path}.criterion is duplicated")
        seen.add(criterion)
        evidence.append(CriterionEvidence(criterion, detail))
    return tuple(evidence)


def _strict_object(content: str, fields: set[str]) -> dict[str, Any]:
    try:
        data = json.loads(
            content, object_pairs_hook=_unique_object, parse_constant=_reject_constant
        )
    except (json.JSONDecodeError, RecursionError) as exc:
        raise ValueError("response must be a single raw JSON object") from exc
    _check_fields(data, fields, "response")
    return data


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"JSON contains a duplicate field: {key!r}")
        result[key] = value
    return result


def _reject_constant(constant: str) -> None:
    raise ValueError(f"JSON contains an illegal constant: {constant}")


def _check_fields(value: Any, fields: set[str], path: str) -> None:
    if not isinstance(value, dict):
        raise ValueError(f"{path} must be an object")
    missing = fields - value.keys()
    if missing:
        raise ValueError(f"{path} is missing required fields: {', '.join(sorted(missing))}")
    if value.keys() - fields:
        raise ValueError(f"{path} contains unknown fields")


def _text(value: Any, path: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{path} must be a non-blank string")
    return value
