"""Known-case builder, on inline teacher and evaluation fixtures."""

from __future__ import annotations

import importlib
import json


def _load_script(name: str):
    return importlib.import_module(f"musdk.tools.{name}")


def _record(record_id, request, category, outcome, calls=(), pending=None, ask_for=()):
    return {
        "id": record_id,
        "request": request,
        "category": category,
        "expected_outcome": outcome,
        "expected_calls": list(calls),
        "expected_pending": pending,
        "expected_ask_for": list(ask_for),
        "notes": "",
    }


def _dataset(*records):
    return {"reference_date": "2026-12-28", "requests": list(records)}


def _done_record(record_id="t-001", request="Mark buy milk as done."):
    return _record(
        record_id, request, "complete_single", "done",
        calls=[{"tool": "complete_task", "args": {"task": 1}}],
    )


def test_build_known_cases_keeps_only_done_records_with_calls(tmp_path):
    module = _load_script("build_known_cases")
    batch = _dataset(
        _done_record(),
        _record("t-002", "Rename buy milk", "missing_value", "ask", pending={
            "tool": "rename_task", "args": {"task": 1}}, ask_for=["title"]),
        _record("t-003", "Book a flight to Rome", "impossible", "decline"),
    )
    source = tmp_path / "batch.json"
    source.write_text(json.dumps(batch), encoding="utf-8")
    out = tmp_path / "known.json"

    assert module.main(["--out", str(out), str(source)]) == 0

    saved = json.loads(out.read_text(encoding="utf-8"))
    assert saved == {
        "mark buy milk as done.": [{"tool": "complete_task", "args": {"task": 1}}],
    }


def test_build_known_cases_rejects_invalid_dataset(tmp_path, capsys):
    module = _load_script("build_known_cases")
    bad = _dataset(_record(
        "t-001", "Mark buy milk as done.", "complete_single", "done",
        calls=[{"tool": "complete_task", "args": {"task": 99}}],
    ))
    source = tmp_path / "bad.json"
    source.write_text(json.dumps(bad), encoding="utf-8")
    out = tmp_path / "known.json"

    assert module.main(["--out", str(out), str(source)]) == 1
    assert not out.exists()
    assert "error:" in capsys.readouterr().err




def test_build_known_cases_rejects_heldout_out_path(tmp_path, capsys):
    module = _load_script("build_known_cases")
    source = tmp_path / "batch.json"
    source.write_text(json.dumps(_dataset(_done_record())), encoding="utf-8")
    out = tmp_path / "HeldOut" / "known.json"

    assert module.main(["--out", str(out), str(source)]) == 1
    assert not out.exists()
    assert "heldout" in capsys.readouterr().err


def test_build_known_cases_rejects_heldout_input_path(tmp_path):
    module = _load_script("build_known_cases")

    assert module.main(["--out", str(tmp_path / "k.json"), str(tmp_path / "heldout" / "b.json")]) == 1


def test_build_known_cases_reads_registry_app_names_at_parse_time(tmp_path, monkeypatch):
    from musdk.contract import registry

    module = _load_script("build_known_cases")
    source = tmp_path / "batch.json"
    source.write_text(json.dumps(_dataset(_done_record())), encoding="utf-8")
    monkeypatch.setattr(registry, "APP_NAMES", ("todo", "late_app"))

    # argparse accepts the late app (choices read dynamically); resolve_app then rejects it, rc 1.
    assert module.main(["--app", "late_app", "--out", str(tmp_path / "k.json"), str(source)]) == 1
