"""The notes example app runs through every musdk stage without an edit to shared code."""

from __future__ import annotations

import importlib
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path

import pytest

from musdk import cli
from musdk import eval as eval_module
from musdk.contract import registry
from musdk.contract.registry import get_app
from musdk.contract.schema import AppError
from musdk.eval import teacher, training_data
from musdk.resources import RESOURCE_DIRS
from musdk.runtime.agent import Call
from musdk.runtime.chat import Session
from musdk.runtime.session_store import SessionStoreError, load_session, save_session

ROOT = Path(__file__).resolve().parents[1]
DATASET = RESOURCE_DIRS["examples"] / "notes_app" / "data" / "requests.json"


@pytest.fixture(scope="module")
def notes():
    """The notes module registered in this test's own registry, whatever else registered a "notes" app.

    The registry copy is private to the module and APP_NAMES is refreshed in the modules that
    bound it at import, as a process that loads the plugin at startup would have it.
    """
    patch = pytest.MonkeyPatch()
    others = {name: spec for name, spec in registry.APPS_BY_NAME.items() if name != "notes"}
    patch.setattr(registry, "APPS_BY_NAME", others)
    patch.setattr(registry, "APP_NAMES", tuple(others))
    patch.delitem(sys.modules, "musdk.examples.notes_app.app", raising=False)
    module = importlib.import_module("musdk.examples.notes_app.app")
    for stale in (eval_module, teacher, training_data):
        patch.setattr(stale, "APP_NAMES", registry.APP_NAMES)
    yield module
    sys.modules.pop("musdk.examples.notes_app.app", None)
    patch.undo()


def _json_lines(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_env_var_plugin_lists_notes_in_a_fresh_process():
    env = {**os.environ, "MUSDK_APPS": "musdk.examples.notes_app.app", "PYTHONPATH": str(ROOT)}
    completed = subprocess.run([sys.executable, "-m", "musdk.cli", "apps", "--json"],
                               capture_output=True, text=True, cwd=ROOT, env=env, check=True)
    apps = {app["name"]: app for app in json.loads(completed.stdout)["apps"]}
    assert [tool["name"] for tool in apps["notes"]["tools"]] == [
        "add_note", "pin_note", "unpin_note", "delete_note"]


def test_check_passes_with_oracle_at_100_percent_and_no_wrong_actions(tmp_path, notes):
    out = tmp_path / "check.json"
    assert cli.main(["check", "--app", "notes", "--file", str(DATASET), "--lexical", "--out", str(out)]) == 0
    oracle = json.loads(out.read_text())["files"][0]["oracle"]
    assert oracle == {"total": 12, "task_successes": 12, "wrong_actions": 0, "failed_ids": []}


def test_dataset_covers_all_four_categories():
    requests = json.loads(DATASET.read_text())["requests"]
    assert len(requests) == 12
    assert {record["category"] for record in requests} == {
        "complete_single", "multi_step", "missing_value", "impossible"}


def test_teacher_prompt_names_the_notes_tools_and_state(capsys, notes):
    assert cli.main(["teacher", "--app", "notes", "--print-prompt", "--count", "3"]) == 0
    prompt = capsys.readouterr().out
    for tool in ("add_note", "pin_note", "unpin_note", "delete_note"):
        assert tool in prompt
    assert "note 1: call mom on Sunday\nnote 2: book ideas (pinned)" in prompt


def test_export_writes_decision_examples_with_notes_state(tmp_path, notes):
    out = tmp_path / "examples.jsonl"
    assert cli.main(["export", "--app", "notes", "--file", str(DATASET), "--out", str(out)]) == 0
    examples = _json_lines(out)
    assert examples
    assert examples[0]["state"]["app_state"] == notes.STARTING_STATE.snapshot()
    assert all(set(example["state"]["app_state"]) == {"notes"} for example in examples)
    assert {example["label"] for example in examples} >= {"yes", "no"}


def test_known_cases_hold_only_done_requests_with_calls(tmp_path, notes):
    out = tmp_path / "known.json"
    assert cli.main(["known-cases", "--app", "notes", "--file", str(DATASET), "--out", str(out)]) == 0
    cases = json.loads(out.read_text())
    done = {record["request"].lower() for record in json.loads(DATASET.read_text())["requests"]
            if record["expected_outcome"] == "done"}
    assert set(cases) == done and len(cases) == 8
    assert cases["pin note 1"] == [{"tool": "pin_note", "args": {"note": 1}}]


def test_teacher_prompt_names_a_text_argument_that_is_not_title(notes):
    prompt = teacher.build_prompt(3, get_app("notes"))

    assert "- Every text value must appear exactly in quoted(request) or phrases(request)" in prompt
    assert "put the text in quotes in the request" in prompt
    assert "title" not in prompt


def test_session_round_trips_a_note_id_and_a_pending_call(tmp_path, notes):
    spec = get_app("notes")
    pending = Call("delete_note", {"note": 2}, 0.8)
    session = Session(state=notes.STARTING_STATE, pending=pending, request="delete note 2",
                      today=date(2026, 12, 28), completed=(Call("pin_note", {"note": 1}, 0.9),))
    path = tmp_path / "session.json"
    save_session(path, session, "notes")
    loaded = load_session(path, spec)
    assert loaded.pending == pending and isinstance(loaded.pending.args["note"], int)
    assert loaded.completed == session.completed and loaded.state == notes.STARTING_STATE


def test_session_load_rejects_a_note_id_that_is_not_an_integer(tmp_path, notes):
    path = tmp_path / "session.json"
    save_session(path, Session(state=notes.STARTING_STATE, pending=Call("pin_note", {"note": 1}, 0.9)), "notes")
    payload = json.loads(path.read_text())
    payload["pending"]["args"]["note"] = "1"
    path.write_text(json.dumps(payload))
    with pytest.raises(SessionStoreError, match="integer"):
        load_session(path, get_app("notes"))


def test_run_rejects_a_wrong_value_type_and_an_unknown_note(notes):
    with pytest.raises(AppError, match="note id"):
        notes.run(notes.STARTING_STATE, "pin_note", {"note": "1"})
    with pytest.raises(AppError, match="note id"):
        notes.run(notes.STARTING_STATE, "pin_note", {"note": True})
    with pytest.raises(AppError, match="no note with id 9"):
        notes.run(notes.STARTING_STATE, "delete_note", {"note": 9})
    with pytest.raises(AppError, match="already pinned"):
        notes.run(notes.STARTING_STATE, "pin_note", {"note": 2})


def test_count_query_hook_answers_without_the_agent(notes):
    spec = get_app("notes")
    today = date(2026, 12, 28)
    assert spec.answer_query("how many notes do I have?", notes.STARTING_STATE, today) == (
        "You have 2 notes (1 pinned).")
    assert spec.answer_query("pin note 1", notes.STARTING_STATE, today) is None


def _recipe(tmp_path: Path, **sections: object) -> Path:
    recipe = {"name": "notes-smoke", "app": "notes", "workdir": str(tmp_path / "run"), "backend": "lexical",
              **sections}
    path = tmp_path / "recipe.json"
    path.write_text(json.dumps(recipe), encoding="utf-8")
    return path


def test_recipe_runs_check_known_cases_export_and_eval_and_writes_provenance(tmp_path, notes):
    recipe = _recipe(
        tmp_path,
        known_cases={"files": [str(DATASET)], "out": str(tmp_path / "run" / "known.json")},
        export={"files": [str(DATASET)], "out": str(tmp_path / "run" / "examples.jsonl")},
        eval={"splits": {"dev": str(DATASET)}},
    )
    assert cli.main(["pipeline", "--recipe", str(recipe)]) == 0
    provenance = json.loads((tmp_path / "run" / "provenance.json").read_text())
    stages = {stage["name"]: stage for stage in provenance["stages"]}
    assert all(stages[name]["status"] == "ok" for name in ("check", "export", "known-cases", "eval"))
    assert stages["known-cases"]["metrics"] == {"cases": 8}
    assert stages["export"]["metrics"]["examples"] == 48
    assert stages["eval"]["metrics"]["dev"]["total"] == 12
    assert provenance["app"] == "notes"


def test_pipeline_dry_run_with_the_laya_adapter_prints_the_rows_command(tmp_path, capsys, notes):
    recipe = _recipe(tmp_path, model_adapter="laya",
                     rows={"input": "mix.jsonl", "out_dir": "rows", "val_fraction": 0.2},
                     eval={"splits": {"dev": str(DATASET)}})
    assert cli.main(["pipeline", "--recipe", str(recipe), "--dry-run", "--only", "rows"]) == 0
    out = capsys.readouterr().out
    assert "-m musdk.tools.export_laya_training --input mix.jsonl --out-dir rows --val-fraction 0.2" in out
    assert not (tmp_path / "run").exists()
