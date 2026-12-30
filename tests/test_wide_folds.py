"""Wide-dev fold data, deterministic assignment and fold-aware evaluation summaries."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import pytest

from musdk.eval.folds import (
    FOLDS,
    assign_wide_folds,
    assign_wider_folds,
    ensure_not_heldout,
    load_fold_map,
)
from musdk.resources import RESOURCE_DIRS

ROOT = Path(__file__).resolve().parents[1]
WIDE_PATH = RESOURCE_DIRS["data"] / "todo" / "dev" / "requests_wide.json"
WIDER_PATH = RESOURCE_DIRS["data"] / "todo" / "dev" / "requests_wider.json"
OLD_DEV_PATH = RESOURCE_DIRS["data"] / "todo" / "dev" / "requests.json"
FOLDS_PATH = RESOURCE_DIRS["data"] / "todo" / "dev" / "wide_folds.json"
WIDER_FOLDS_PATH = RESOURCE_DIRS["data"] / "todo" / "dev" / "wider_folds.json"
SCRIPT_PATH = ROOT / "scripts" / "evaluate_folds.py"

EXPECTED_BY_CATEGORY = {
    "complete_single": {"tuning": 36, "calibration": 19, "validation": 21},
    "multi_step": {"tuning": 11, "calibration": 6, "validation": 6},
    "missing_value": {"tuning": 12, "calibration": 6, "validation": 7},
    "impossible": {"tuning": 11, "calibration": 6, "validation": 6},
}
EXPECTED_FOLDS = {"tuning": 70, "calibration": 37, "validation": 40}
EXPECTED_WIDER_BY_CATEGORY = {
    "complete_single": {"total": 152, "tuning": 72, "calibration": 38, "validation": 42},
    "multi_step": {"total": 47, "tuning": 22, "calibration": 12, "validation": 13},
    "missing_value": {"total": 48, "tuning": 23, "calibration": 12, "validation": 13},
    "impossible": {"total": 47, "tuning": 22, "calibration": 12, "validation": 13},
}
EXPECTED_WIDER_FOLDS = {"tuning": 139, "calibration": 74, "validation": 81}


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def test_wide_fold_file_covers_every_id_once_and_keeps_old_dev():
    dataset = _load_json(WIDE_PATH)
    old_dev = _load_json(OLD_DEV_PATH)
    raw_folds = _load_json(FOLDS_PATH)
    assignments = raw_folds["assignments"]
    wide_ids = {record["id"] for record in dataset["requests"]}
    old_ids = {record["id"] for record in old_dev["requests"]}

    assert raw_folds["seed"] == 0
    assert set(assignments) == wide_ids
    assert len(assignments) == len(wide_ids)
    assert set(assignments.values()) == set(FOLDS)
    assert old_ids <= set(assignments)
    assert Counter(assignments.values()) == Counter(EXPECTED_FOLDS)


def test_wide_fold_file_counts_match_the_requested_stratification():
    dataset = _load_json(WIDE_PATH)
    raw_folds = _load_json(FOLDS_PATH)
    assignments = raw_folds["assignments"]
    categories_by_id = {record["id"]: record["category"] for record in dataset["requests"]}

    assert raw_folds["counts"]["total"] == len(assignments) == 147
    assert raw_folds["counts"]["folds"] == EXPECTED_FOLDS
    for category, expected in EXPECTED_BY_CATEGORY.items():
        assert raw_folds["counts"]["by_category"][category]["total"] == sum(expected.values())
        for fold in FOLDS:
            actual = sum(
                assignments[request_id] == fold
                for request_id, name in categories_by_id.items()
                if name == category
            )
            assert actual == expected[fold]


def test_wide_fold_assignment_is_deterministic_and_seeded():
    dataset = _load_json(WIDE_PATH)
    loaded = load_fold_map(FOLDS_PATH, expected_ids={r["id"] for r in dataset["requests"]})

    regenerated = assign_wide_folds(dataset, seed=0)
    other_seed = assign_wide_folds(dataset, seed=1)

    assert regenerated.assignments == loaded.assignments
    assert regenerated.counts == loaded.counts
    assert assign_wide_folds(dataset, seed=0).assignments == regenerated.assignments
    assert other_seed.assignments != regenerated.assignments
    assert other_seed.counts == regenerated.counts


def test_load_fold_map_rejects_missing_extra_duplicate_and_unknown_ids(tmp_path):
    valid = {"seed": 0, "assignments": {"a": "tuning", "b": "validation"}}
    path = tmp_path / "folds.json"
    path.write_text(json.dumps(valid), encoding="utf-8")
    with pytest.raises(ValueError, match="missing"):
        load_fold_map(path, expected_ids={"a", "b", "c"})
    with pytest.raises(ValueError, match="extra"):
        load_fold_map(path, expected_ids={"a"})

    duplicate = tmp_path / "duplicate.json"
    duplicate.write_text('{"assignments": {"a": "tuning", "a": "validation"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate key"):
        load_fold_map(duplicate)

    unknown = tmp_path / "unknown.json"
    unknown.write_text('{"assignments": {"a": "test"}}', encoding="utf-8")
    with pytest.raises(ValueError, match="unknown fold"):
        load_fold_map(unknown)


def test_wider_fold_file_covers_every_id_once_and_preserves_wide_folds():
    dataset = _load_json(WIDER_PATH)
    old_folds = _load_json(FOLDS_PATH)["assignments"]
    raw_folds = _load_json(WIDER_FOLDS_PATH)
    assignments = raw_folds["assignments"]
    wider_ids = {record["id"] for record in dataset["requests"]}

    assert raw_folds["seed"] == 0
    assert raw_folds["dataset"] == "data/todo/dev/requests_wider.json"
    assert "heldout" not in raw_folds["dataset"].casefold()
    assert set(assignments) == wider_ids
    assert len(assignments) == len(wider_ids) == 294
    assert set(assignments.values()) == set(FOLDS)
    for request_id, fold in old_folds.items():
        assert assignments[request_id] == fold
    assert Counter(assignments.values()) == Counter(EXPECTED_WIDER_FOLDS)
    assert abs(EXPECTED_WIDER_FOLDS["tuning"] - 140) <= 2
    assert abs(EXPECTED_WIDER_FOLDS["calibration"] - 74) <= 2
    assert abs(EXPECTED_WIDER_FOLDS["validation"] - 80) <= 2


def test_wider_fold_file_counts_match_the_requested_stratification():
    dataset = _load_json(WIDER_PATH)
    raw_folds = _load_json(WIDER_FOLDS_PATH)
    assignments = raw_folds["assignments"]
    categories_by_id = {record["id"]: record["category"] for record in dataset["requests"]}

    assert raw_folds["counts"]["total"] == len(assignments) == 294
    assert raw_folds["counts"]["folds"] == EXPECTED_WIDER_FOLDS
    for category, expected in EXPECTED_WIDER_BY_CATEGORY.items():
        assert raw_folds["counts"]["by_category"][category] == expected
        for fold in FOLDS:
            actual = sum(
                assignments[request_id] == fold
                for request_id, name in categories_by_id.items()
                if name == category
            )
            assert actual == expected[fold]


def test_wider_fold_assignment_is_deterministic_and_preserves_existing():
    dataset = _load_json(WIDER_PATH)
    old_assignments = _load_json(FOLDS_PATH)["assignments"]
    loaded = load_fold_map(WIDER_FOLDS_PATH,
                           expected_ids={record["id"] for record in dataset["requests"]})

    regenerated = assign_wider_folds(dataset, old_assignments, seed=0)
    other_seed = assign_wider_folds(dataset, old_assignments, seed=1)

    assert regenerated.assignments == loaded.assignments
    assert regenerated.counts == loaded.counts
    assert assign_wider_folds(dataset, old_assignments, seed=0).assignments == regenerated.assignments
    assert other_seed.assignments != regenerated.assignments
    assert {request_id: other_seed.assignments[request_id] for request_id in old_assignments} == old_assignments
    assert other_seed.counts == regenerated.counts


def test_fold_helpers_reject_heldout_paths(tmp_path):
    with pytest.raises(ValueError, match="heldout"):
        ensure_not_heldout(tmp_path / "heldout" / "requests.json")
    with pytest.raises(ValueError, match="heldout"):
        load_fold_map(tmp_path / "heldout" / "wide_folds.json")


def test_path_guard_refuses_case_dash_symlink_and_relative_forms(tmp_path, monkeypatch):
    (tmp_path / "heldout").mkdir()
    shortcut = tmp_path / "shortcut"
    shortcut.symlink_to(tmp_path / "heldout", target_is_directory=True)
    monkeypatch.chdir(tmp_path)
    for refused in (
        tmp_path / "HeldOut" / "requests.json",
        tmp_path / "held-out" / "requests.json",
        tmp_path / "Held-Out" / "requests.json",
        shortcut / "requests.json",
        Path("heldout") / "requests.json",
        Path("shortcut") / ".." / "heldout" / "requests.json",
        Path("data") / ".." / "heldout" / "requests.json",
    ):
        with pytest.raises(ValueError, match="heldout"):
            ensure_not_heldout(refused)
    assert ensure_not_heldout("dev/requests.json") == Path("dev/requests.json")


def sample_dataset() -> dict[str, object]:
    return {
        "reference_date": "2026-12-28",
        "requests": [
            {
                "id": "wide-001",
                "request": "mark buy milk as done",
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [{"tool": "complete_task", "args": {"task": 1}}],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "",
            },
            {
                "id": "wide-002",
                "request": "complete buy milk and set call the dentist due on friday",
                "category": "multi_step",
                "expected_outcome": "done",
                "expected_calls": [
                    {"tool": "complete_task", "args": {"task": 1}},
                    {"tool": "set_due_date", "args": {"task": 2, "due": "2027-01-01"}},
                ],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "",
            },
            {
                "id": "wide-003",
                "request": "rename buy milk",
                "category": "missing_value",
                "expected_outcome": "ask",
                "expected_calls": [],
                "expected_pending": {"tool": "rename_task", "args": {"task": 1}},
                "expected_ask_for": ["title"],
                "notes": "",
            },
            {
                "id": "wide-004",
                "request": "book a flight to Rome",
                "category": "impossible",
                "expected_outcome": "decline",
                "expected_calls": [],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "",
            },
        ],
    }


def write_fold_fixture(tmp_path: Path) -> tuple[Path, Path]:
    dataset = tmp_path / "requests.json"
    dataset.write_text(json.dumps(sample_dataset()), encoding="utf-8")
    folds = tmp_path / "folds.json"
    folds.write_text(json.dumps({
        "seed": 0,
        "assignments": {
            "wide-001": "tuning",
            "wide-002": "calibration",
            "wide-003": "validation",
            "wide-004": "validation",
        },
    }), encoding="utf-8")
    return dataset, folds


def sample_report() -> dict[str, object]:
    return {
        "records": [
            {"id": "wide-001", "category": "complete_single", "task_success": False,
             "wrong_actions": 1, "outcome": "stuck"},
            {"id": "wide-002", "category": "multi_step", "task_success": True,
             "wrong_actions": 0, "outcome": "done"},
            {"id": "wide-003", "category": "missing_value", "task_success": True,
             "wrong_actions": 0, "outcome": "ask"},
            {"id": "wide-004", "category": "impossible", "task_success": False,
             "wrong_actions": 1, "outcome": "done"},
        ],
    }


