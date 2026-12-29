"""Stress slice validation dataset."""

from __future__ import annotations

import json

from musdk import eval as eval_module
from musdk.apps.todo import TOOLS_BY_NAME
from musdk.eval import CATEGORIES, validate_dataset
from musdk.resources import RESOURCE_DIRS
from musdk.runtime.reasoning import split_request

STRESS_PATH = RESOURCE_DIRS["data"] / "todo" / "stress" / "requests.json"


def tiny_dataset():
    return {
        "reference_date": "2026-12-28",
        "slices": {
            "single": "one direct action",
            "ambiguous": "a required value is missing",
            "out_of_app": "outside the to-do app",
        },
        "requests": [
            {
                "id": "t-001",
                "slice": "single",
                "request": "tick off buy milk",
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "complete_task", "args": {"task": 1}}],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "",
            },
            {
                "id": "t-002",
                "slice": "ambiguous",
                "request": "Rename buy milk",
                "category": "missing_value",
                "expected_outcome": "ask",
                "expected_calls": [],
                "expected_pending": {"tool": "rename_task", "args": {"task": 1}},
                "expected_ask_for": ["title"],
                "notes": "",
            },
            {
                "id": "t-003",
                "slice": "out_of_app",
                "request": "Book a flight to Lisbon",
                "category": "impossible",
                "expected_outcome": "decline",
                "expected_calls": [],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "",
            },
        ],
    }


def multi_step_dataset():
    return {
        "reference_date": "2026-12-28",
        "slices": {"two_clauses": "two actions separated by a semicolon"},
        "requests": [{
            "id": "t-multi",
            "slice": "two_clauses",
            "request": "tick off buy milk; tick off call the dentist",
            "category": "multi_step",
            "expected_outcome": "done",
            "expected_calls": [
                {"tool": "complete_task", "args": {"task": 1}},
                {"tool": "complete_task", "args": {"task": 2}},
            ],
            "expected_pending": None,
            "expected_ask_for": [],
            "notes": "",
        }],
    }


def test_stress_dataset_validates_and_covers_slices_categories_and_tools():
    dataset = json.loads(STRESS_PATH.read_text(encoding="utf-8"))
    today, records = validate_dataset(dataset)

    assert today.isoformat() == "2026-12-28"
    assert 28 <= len(records) <= 32
    assert {record.category for record in records} == set(CATEGORIES)
    used_tools = {call.tool for record in records for call in record.expected_calls}
    assert used_tools == set(TOOLS_BY_NAME)
    slice_names = {raw["slice"] for raw in dataset["requests"]}
    assert slice_names == set(dataset["slices"])
    assert all(raw["slice"] for raw in dataset["requests"])
    report = eval_module.evaluate_dataset(dataset, "oracle")
    assert report["task_successes"] == report["total"] == len(records)
    assert report["wrong_actions"] == 0


def test_split_request_marks_the_multi_step_fixture_splittable():
    request = multi_step_dataset()["requests"][0]["request"]
    assert len(split_request(request)) == 2
