"""Build the wheel, install it in a clean virtual environment and run the CLI from there.

The checkout is not on the path: every command runs from an empty directory against the installed
package, so a missing data file, config or tool module fails here and not on a user's machine.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
pytestmark = [pytest.mark.wheel, pytest.mark.skipif(shutil.which("uv") is None, reason="needs uv")]

PLUGIN = """
from dataclasses import replace

from musdk.contract.registry import AppSpec, register_app
from musdk.examples.notes_app.app import APP, STARTING_STATE, TOOLS_BY_NAME, state_from_snapshot

register_app(AppSpec("memo", replace(APP, name="memo"), STARTING_STATE, TOOLS_BY_NAME, state_from_snapshot))
"""


class Installed:
    def __init__(self, venv: Path, work: Path) -> None:
        self.venv, self.work = venv, work
        self.env = {key: value for key, value in os.environ.items()
                    if key not in {"PYTHONPATH", "MUSDK_APPS", "MUSDK_BACKENDS"}}

    def musdk(self, *args: str, env: dict[str, str] | None = None, ok: bool = True) -> str:
        done = subprocess.run([str(self.venv / "bin" / "musdk"), *args], cwd=self.work, text=True,
                              capture_output=True, env={**self.env, **(env or {})}, check=False)
        if ok:
            assert done.returncode == 0, f"musdk {' '.join(args)}\n{done.stdout}\n{done.stderr}"
        return done.stdout

    def resource(self, name: str) -> Path:
        return Path(json.loads(self.musdk("resources", "--json"))[name])


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    base = tmp_path_factory.mktemp("wheel")
    dist = base / "dist"
    subprocess.run(["uv", "build", "--wheel", "--out-dir", str(dist), str(ROOT)], check=True,
                   capture_output=True, cwd=base)
    wheel = next(dist.glob("musdk_ai-*.whl"))
    venv = base / "venv"
    subprocess.run(["uv", "venv", "-q", str(venv), "--python", sys.executable], check=True, cwd=base)
    subprocess.run(["uv", "pip", "install", "-q", "--python", str(venv / "bin" / "python"), str(wheel)],
                   check=True, cwd=base)
    work = base / "work"
    work.mkdir()
    return Installed(venv, work)


def test_version_apps_and_doctor(installed):
    assert installed.musdk("--version").startswith("musdk 0.1")
    assert "todo" in installed.musdk("apps")
    report = json.loads(installed.musdk("doctor", "--json"))
    assert all(report["resources"].values())
    assert str(ROOT) not in report["package_root"]


def test_check_eval_teacher_export_and_known_cases_read_the_bundled_data(installed):
    data = installed.resource("data")
    todo, table = data / "todo" / "dev" / "requests.json", data / "table" / "requests.json"
    assert "50/50" in installed.musdk("check", "--app", "todo", "--file", str(todo), "--lexical")
    assert "14 requests" in installed.musdk("eval", "--app", "table", "--file", str(table), "--backend", "lexical")
    assert "to-do" in installed.musdk("teacher", "--app", "todo", "--print-prompt", "--count", "2")
    installed.musdk("export", "--app", "table", "--file", str(table), "--out", "ex.jsonl")
    assert (installed.work / "ex.jsonl").stat().st_size > 0
    installed.musdk("known-cases", "--app", "table", "--file", str(table), "--out", "known.json")
    assert json.loads((installed.work / "known.json").read_text())


def test_gate_compares_two_eval_reports(installed):
    todo = installed.resource("data") / "todo" / "dev" / "requests.json"
    for name in ("champion", "candidate"):
        installed.musdk("eval", "--app", "todo", "--file", str(todo), "--backend", "oracle",
                        "--split", "validation", "--out", f"{name}.json")
    # Two identical reports are a valid gate run that fails: nothing improved.
    out = installed.musdk("gate", "--champion", "champion.json", "--candidate", "candidate.json", ok=False)
    assert "FAIL" in out
    assert "task success 50/50" in out


def test_pipeline_runs_check_eval_and_the_tool_stages_from_the_wheel(installed):
    todo = installed.resource("data") / "todo" / "dev" / "requests.json"
    recipe = {"name": "wheel", "app": "todo", "workdir": "run", "backend": "lexical",
              "model_adapter": "laya",
              "eval": {"splits": {"dev": str(todo)}},
              "export": {"files": [str(todo)], "out": "run/examples.jsonl"},
              "mix": {"input": "run/examples.jsonl", "out": "run/mix.jsonl"},
              "rows": {"input": "run/mix.jsonl", "out_dir": "run/rows"}}
    (installed.work / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    installed.musdk("pipeline", "--recipe", "recipe.json", "--only", "check,eval")
    installed.musdk("pipeline", "--recipe", "recipe.json", "--only", "export,mix,rows")
    provenance = json.loads((installed.work / "run" / "provenance.json").read_text())
    stages = {stage["name"]: stage["status"] for stage in provenance["stages"]}
    assert stages["mix"] == stages["rows"] == "ok"
    assert (installed.work / "run" / "rows").is_dir()


def test_packaged_recipe_resolves_its_data_and_runs_dry(installed):
    recipe = installed.resource("recipes") / "todo-smoke.json"
    out = installed.musdk("pipeline", "--recipe", str(recipe), "--dry-run")
    assert "musdk check --app todo" in out
    assert str(installed.resource("data")) in out


def test_build_onnx_dry_run_names_the_installed_tool_module(installed):
    for family, module in (("crivo", "build_crivo_onnx"), ("laya", "build_laya_onnx")):
        out = installed.musdk("build-onnx", "--family", family, "--checkpoint", "ck", "--out", "art", "--dry-run")
        assert f"-m musdk.tools.{module}" in out
    probe = "import importlib.util as u; assert u.find_spec('musdk.tools.build_crivo_onnx')"
    subprocess.run([str(installed.venv / "bin" / "python"), "-c", probe], check=True, cwd=installed.work)
    assert (installed.resource("examples").parent / "tools" / "laya_onnx" / "LICENSE").is_file()


def test_serve_help_works_without_the_demo_extra(installed):
    assert "--lexical" in installed.musdk("serve", "--help")


def test_notes_example_and_an_external_plugin_load_through_musdk_apps(installed, tmp_path):
    notes = installed.musdk("apps", "--json", env={"MUSDK_APPS": "musdk.examples.notes_app.app"})
    assert "notes" in [app["name"] for app in json.loads(notes)["apps"]]
    plugin_dir = tmp_path / "plugins"
    plugin_dir.mkdir()
    (plugin_dir / "memo_plugin.py").write_text(PLUGIN, encoding="utf-8")
    env = {"MUSDK_APPS": "memo_plugin", "PYTHONPATH": str(plugin_dir)}
    assert "memo" in [app["name"] for app in json.loads(installed.musdk("apps", "--json", env=env))["apps"]]
