"""Scripts, folds and eval plumbing run on the table app, not only on todo."""

from __future__ import annotations

import importlib
import json
from datetime import date
from pathlib import Path

import pytest

from musdk.contract.registry import get_app
from musdk.eval import OracleBackend, evaluate_record, validate_dataset
from musdk.eval.folds import assign_folds

RENAME = 'rename column role to "title"'


def _load_script(name: str):
    return importlib.import_module(f"musdk.tools.{name}")


def _table_record(record_id="table-001", request=RENAME, tool="rename_column"):
    return {
        "id": record_id,
        "request": request,
        "category": "complete_single",
        "expected_outcome": "done",
        "expected_calls": [{"tool": tool, "args": {"old": "role", "new": "title"}}],
        "expected_pending": None,
        "expected_ask_for": [],
    }


def _write(tmp_path: Path, name: str, *records: dict) -> Path:
    path = tmp_path / name
    path.write_text(json.dumps({"reference_date": "2026-12-28", "requests": list(records)}))
    return path


def test_build_known_cases_saves_table_call_under_normalised_request(tmp_path):
    builder = _load_script("build_known_cases")
    source = _write(tmp_path, "teacher.json",
                    _table_record(request='  Rename   COLUMN role to "title" '))

    cases = builder.build_cases([source], app="table")

    assert cases == {RENAME: [{"tool": "rename_column", "args": {"old": "role", "new": "title"}}]}
    out = tmp_path / "known.json"
    assert builder.main([str(source), "--app", "table", "--out", str(out)]) == 0
    assert json.loads(out.read_text()) == cases


def test_build_known_cases_rejects_a_todo_tool_for_table(tmp_path, capsys):
    builder = _load_script("build_known_cases")
    source = _write(tmp_path, "wrong.json", _table_record(tool="add_task"))

    assert builder.main([str(source), "--app", "table", "--out", str(tmp_path / "k.json")]) == 1
    assert "error:" in capsys.readouterr().err


def test_build_known_cases_refuses_heldout_paths(tmp_path):
    builder = _load_script("build_known_cases")
    (tmp_path / "heldout").mkdir()
    source = _write(tmp_path / "heldout", "requests.json", _table_record())

    with pytest.raises(ValueError, match="heldout"):
        builder.build_cases([source], app="table")


def _folds_dataset(counts: dict[str, int]) -> dict:
    return {"requests": [
        {"id": f"{category}-{index}", "category": category}
        for category, count in counts.items() for index in range(count)
    ]}


def test_assign_folds_covers_every_id_once_and_stratifies_each_category():
    counts = {"complete_single": 8, "multi_step": 4, "missing_value": 3, "impossible": 5}
    folds = assign_folds(_folds_dataset(counts))

    assert len(folds.assignments) == sum(counts.values())
    for category, total in counts.items():
        sizes = [sum(1 for request_id, fold in folds.assignments.items()
                     if request_id.startswith(category) and fold == name)
                 for name in ("tuning", "calibration", "validation")]
        assert sum(sizes) == total
        assert sizes[0] >= sizes[1] >= sizes[2]
    assert folds.counts["folds"] == {"tuning": 10, "calibration": 5, "validation": 5}


def test_assign_folds_is_deterministic_and_checks_fractions():
    dataset = _folds_dataset({"complete_single": 6})

    assert assign_folds(dataset, seed=3).assignments == assign_folds(dataset, seed=3).assignments
    with pytest.raises(ValueError, match="sum to 1"):
        assign_folds(dataset, fractions={"tuning": 0.5, "calibration": 0.5, "validation": 0.5})
    with pytest.raises(ValueError, match="fractions need"):
        assign_folds(dataset, fractions={"tuning": 1.0})


def test_evaluate_record_with_reasoning_runs_on_table():
    spec = get_app("table")
    _, records = validate_dataset({"reference_date": "2026-12-28", "requests": [_table_record()]},
                                  app=spec)
    record = records[0]

    result = evaluate_record(record, OracleBackend(record, spec), date(2026, 12, 28),
                             reasoning=True, app=spec)

    assert result["task_success"] is True
    assert result["calls"] == [{"tool": "rename_column", "args": {"old": "role", "new": "title"}}]


