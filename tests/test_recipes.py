"""Every recipe that ships with the package must dry-run and run its check and eval stages."""

from __future__ import annotations

import json

import pytest

from musdk import cli, pipeline
from musdk.resources import RESOURCE_DIRS, expand_recipe_tokens

RECIPES = sorted(RESOURCE_DIRS["recipes"].glob("*.json"))


def test_recipes_ship():
    assert {path.stem for path in RECIPES} >= {"todo-smoke", "table-smoke"}


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.stem)
def test_packaged_recipe_dry_runs_and_passes_check_and_eval(recipe, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["pipeline", "--recipe", str(recipe), "--dry-run"]) == 0
    assert str(RESOURCE_DIRS["data"]) in capsys.readouterr().out
    assert cli.main(["pipeline", "--recipe", str(recipe), "--only", "check,eval"]) == 0


def _write_recipe(path, **extra):
    recipe = {"name": "no-heldout-leak", "app": "todo", "workdir": "runs/x", "backend": "lexical",
              "eval": {"splits": {"validation": str(RESOURCE_DIRS["data"] / "todo/dev/requests.json")}},
              **extra}
    path.write_text(json.dumps(recipe), encoding="utf-8")
    return path


def test_recipe_name_containing_heldout_is_not_a_path(tmp_path):
    recipe = pipeline.load_recipe(_write_recipe(tmp_path / "r.json"))

    assert recipe["name"] == "no-heldout-leak"


@pytest.mark.parametrize("extra", [
    {"export": {"files": ["data/heldout/x.json"], "out": "o.jsonl"}},
    {"calibration": "heldout/calibration.json"},
    {"workdir": "runs/heldout"},
    {"train": {"base": "models/heldout/base", "data": "d", "out": "o"}},
])
def test_recipe_path_fields_still_refuse_heldout(tmp_path, extra):
    with pytest.raises(ValueError, match="heldout"):
        pipeline.load_recipe(_write_recipe(tmp_path / "r.json", **extra))


@pytest.mark.parametrize("only", ["", ","])
def test_empty_only_is_rejected_instead_of_running_every_stage(tmp_path, monkeypatch, capsys, only):
    monkeypatch.chdir(tmp_path)
    recipe = _write_recipe(tmp_path / "r.json")

    assert cli.main(["pipeline", "--recipe", str(recipe), "--only", only]) != 0
    assert "--only needs at least one stage" in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_failed_stage_error_is_printed_to_stderr(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    recipe = _write_recipe(tmp_path / "r.json", model_adapter="crivo", train={"out": "m"})

    assert cli.main(["pipeline", "--recipe", str(recipe), "--only", "train"]) == 1
    captured = capsys.readouterr()
    assert "error: stage 'train' failed: " in captured.err
    assert "pipeline failed: wrote" in captured.out


def test_provenance_records_env_and_partial_run_keeps_full_record(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MUSDK_APPS", "musdk.examples.notes_app.app")
    recipe = _write_recipe(tmp_path / "r.json")
    target = tmp_path / "runs/x/provenance.json"

    assert cli.main(["pipeline", "--recipe", str(recipe)]) == 0
    full = json.loads(target.read_text(encoding="utf-8"))
    assert full["partial"] is False
    assert full["environment"] == {"MUSDK_APPS": "musdk.examples.notes_app.app",
                                   "MUSDK_BACKENDS": None, "MUSDK_MODELS": None}

    assert cli.main(["pipeline", "--recipe", str(recipe), "--only", "eval"]) == 0
    assert json.loads(target.read_text(encoding="utf-8")) == full
    assert json.loads((target.parent / "provenance-partial.json").read_text(encoding="utf-8"))["partial"] is True


def test_recipe_tokens_use_word_boundaries_and_support_recipes():
    expanded = expand_recipe_tokens('["$MUSDK_DATA/a", "$MUSDK_DATAFOO", "$MUSDK_RECIPES/b"]')

    assert str(RESOURCE_DIRS["data"]) + "/a" in expanded
    assert "$MUSDK_DATAFOO" in expanded
    assert str(RESOURCE_DIRS["recipes"]) + "/b" in expanded
