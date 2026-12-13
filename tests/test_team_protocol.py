import json

import pytest

from taskpaw.agent.team_protocol import (
    ReviewStatus,
    WorkerStatus,
    parse_review,
    parse_worker_delivery,
)

APPROVAL = '{"approved":true,"summary":"Verified","issues":[]}'
CRITERIA = ("Criterion A", "Criterion B")


def test_review_accepts_only_explicit_well_formed_verdicts():
    assert parse_review(f"  {APPROVAL}\n").status == ReviewStatus.APPROVED
    verdict = parse_review('{"approved":false,"summary":"Incomplete","issues":["Missing A"]}')
    assert verdict.status == ReviewStatus.REJECTED
    assert verdict.issues == ("Missing A",)


@pytest.mark.parametrize("approved", ['"true"', '"false"', "1", "null", "[]", "{}"])
def test_review_rejects_non_boolean_approval(approved):
    assert parse_review(APPROVAL.replace("true", approved)).status == ReviewStatus.INVALID


@pytest.mark.parametrize(
    "content",
    [
        '{"approved":true,"issues":[]}',
        '{"approved":true,"summary":" ","issues":[]}',
        '{"approved":true,"summary":"ok","issues":"none"}',
        '{"approved":true,"summary":"ok","issues":["an issue"]}',
        '{"approved":false,"summary":"ok","issues":[]}',
        '{"approved":false,"summary":"ok","issues":[" "]}',
        '{"approved":true,"summary":"ok","issues":[],"extra":0}',
        '{"approved":false,"approved":true,"summary":"ok","issues":[]}',
        '{"approved":true,"summary":NaN,"issues":[]}',
        '{"approved":true,"summary":Infinity,"issues":[]}',
        '{"approved":true,"summary":-Infinity,"issues":[]}',
        "通过",
        "[]",
        "",
        f"```json\n{APPROVAL}\n```",
        APPROVAL + " explanation",
        APPROVAL * 2,
    ],
)
def test_review_rejects_invalid_protocol(content):
    assert parse_review(content).status == ReviewStatus.INVALID


def _delivery():
    return {
        "status": "completed",
        "summary": "Verified",
        "changed_files": [],
        "tests": [],
        "known_issues": [],
        "criteria_evidence": [
            {"criterion": criterion, "evidence": "Observed"} for criterion in CRITERIA
        ],
    }


@pytest.mark.parametrize("status", ["completed", "blocked", "failed"])
def test_worker_accepts_valid_deliveries(status):
    data = _delivery()
    data["status"] = status
    if status != "completed":
        data["known_issues"] = ["Test environment unavailable"]
        data["criteria_evidence"].pop()
    result = parse_worker_delivery(json.dumps(data), CRITERIA)
    assert result.status == status
    assert json.loads(result.to_json()) == data


@pytest.mark.parametrize(
    ("key", "value", "expected_path"),
    [
        ("status", "invalid", "status"),
        ("summary", " ", "summary"),
        ("changed_files", "app.py", "changed_files"),
        ("tests", [0], "tests[0]"),
        ("known_issues", [None], "known_issues[0]"),
        ("criteria_evidence", [], "criteria_evidence"),
        ("criteria_evidence", [None], "criteria_evidence[0]"),
        (
            "criteria_evidence",
            [{"criterion": "Unknown", "evidence": "x"}],
            "criteria_evidence[0].criterion",
        ),
        (
            "criteria_evidence",
            [{"criterion": CRITERIA[0], "evidence": "x"}] * 2,
            "criteria_evidence[1].criterion",
        ),
        (
            "criteria_evidence",
            [{"criterion": CRITERIA[0], "evidence": 0}],
            "criteria_evidence[0].evidence",
        ),
        (
            "criteria_evidence",
            [{"criterion": CRITERIA[0], "evidence": "x", "extra": 0}],
            "criteria_evidence[0]",
        ),
        ("extra", 0, "unknown fields"),
    ],
)
def test_worker_rejects_invalid_fields(key, value, expected_path):
    data = _delivery()
    data[key] = value
    result = parse_worker_delivery(json.dumps(data), CRITERIA)
    assert result.status == WorkerStatus.INVALID
    assert expected_path in result.error


def test_worker_rejects_non_raw_json_and_duplicate_nested_keys():
    valid = json.dumps(_delivery())
    duplicate = valid.replace('"evidence":', '"evidence":"forged", "evidence":')
    invalid = ["done", valid + valid, duplicate, f"```json\n{valid}\n```"]
    assert all(
        parse_worker_delivery(item, CRITERIA).status == WorkerStatus.INVALID for item in invalid
    )
