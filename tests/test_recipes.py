"""Every recipe that ships with the package must dry-run and run its check and eval stages."""

from __future__ import annotations

import pytest

from musdk import cli
from musdk.resources import RESOURCE_DIRS

RECIPES = sorted(RESOURCE_DIRS["recipes"].glob("*.json"))


def test_recipes_ship():
    assert {path.stem for path in RECIPES} >= {"todo-smoke", "table-smoke"}


@pytest.mark.parametrize("recipe", RECIPES, ids=lambda path: path.stem)
def test_packaged_recipe_dry_runs_and_passes_check_and_eval(recipe, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert cli.main(["pipeline", "--recipe", str(recipe), "--dry-run"]) == 0
    assert str(RESOURCE_DIRS["data"]) in capsys.readouterr().out
    assert cli.main(["pipeline", "--recipe", str(recipe), "--only", "check,eval"]) == 0
