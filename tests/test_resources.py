from pathlib import Path

import pytest

from musdk.resources import (
    RESOURCE_DIRS,
    default_datasets,
    resolve_calibration,
    resolve_dataset,
    resolve_known_cases,
    resolve_recipe,
)

DATA = RESOURCE_DIRS["data"]
NOTES = RESOURCE_DIRS["examples"] / "notes_app" / "data" / "requests.json"


def test_resolve_dataset_handles_split_aliases_and_relative_data_paths(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert resolve_dataset("dev", "todo") == DATA / "todo/dev/requests.json"
    assert resolve_dataset("dev-wide", "todo") == DATA / "todo/dev/requests_wide.json"
    assert resolve_dataset("dev-wider", "todo") == DATA / "todo/dev/requests_wider.json"
    assert resolve_dataset("stress", "todo") == DATA / "todo/stress/requests.json"
    assert resolve_dataset("stress-wide", "todo") == DATA / "todo/stress/requests_wide.json"
    assert resolve_dataset("dev", "table") == DATA / "table/requests.json"
    assert resolve_dataset("dev", "notes") == NOTES
    assert resolve_dataset("todo/dev/requests.json", "todo") == DATA / "todo/dev/requests.json"
    assert resolve_dataset("nope/x.json", "todo") == Path("nope/x.json")


def test_resolve_dataset_prefers_existing_local_file_over_alias(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "dev").write_text("[]")
    assert resolve_dataset("dev", "todo") == Path("dev")


def test_default_datasets_returns_bundled_sets_and_rejects_unknown_app():
    assert default_datasets("todo") == [DATA / "todo/dev/requests.json"]
    assert default_datasets("todo", all_splits=True) == [
        DATA / "todo/dev/requests.json",
        DATA / "todo/stress/requests.json",
    ]
    assert default_datasets("table") == [DATA / "table/requests.json"]
    assert default_datasets("notes") == [NOTES]
    with pytest.raises(ValueError, match="--file"):
        default_datasets("custom")


def test_resolve_calibration_known_cases_and_recipe_shortcuts(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    configs, examples, recipes = (RESOURCE_DIRS[k] for k in ("configs", "examples", "recipes"))
    assert resolve_calibration("laya-v2") == configs / "laya-v2.json"
    assert resolve_calibration("laya-v2.json") == configs / "laya-v2.json"
    assert resolve_known_cases("todo") == examples / "known_cases/todo.json"
    assert resolve_recipe("todo-smoke") == recipes / "todo-smoke.json"

    (tmp_path / "laya-v2.json").write_text("{}")
    (tmp_path / "todo").write_text("{}")
    (tmp_path / "todo-smoke").write_text("{}")
    assert resolve_calibration("laya-v2.json") == Path("laya-v2.json")
    assert resolve_known_cases("todo") == Path("todo")
    assert resolve_recipe("todo-smoke") == Path("todo-smoke")

    assert resolve_calibration("missing.json") == Path("missing.json")
    assert resolve_known_cases("missing") == Path("missing")
    assert resolve_recipe("missing") == Path("missing")


def test_resolve_in_dir_never_appends_json_to_absolute_paths_outside_base(tmp_path):
    sibling = tmp_path / "cal.json"
    sibling.write_text("{}")
    bare_abs = tmp_path / "cal"
    assert resolve_calibration(bare_abs) == bare_abs
    assert resolve_known_cases(bare_abs) == bare_abs
    assert resolve_recipe(bare_abs) == bare_abs
