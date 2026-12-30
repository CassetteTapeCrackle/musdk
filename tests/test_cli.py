"""musdk CLI, recipe pipeline and artifact checksum tests; no models, network or gradio needed."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from musdk import cli, pipeline
from musdk.backends.lexical import LexicalBackend
from musdk.models import artifacts
from musdk.resources import RESOURCE_DIRS
from musdk.runtime.agent import Agent
from musdk.runtime.reasoning import ReasoningAgent
from musdk.tools import build_known_cases

ROOT = Path(__file__).resolve().parents[1]
DEV = RESOURCE_DIRS["data"] / "todo" / "dev" / "requests.json"
TABLE = RESOURCE_DIRS["data"] / "table" / "requests.json"


def _write(path: Path, payload: object) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def _records_report(successes: int, total: int = 10) -> dict[str, object]:
    records = [{"id": f"s-{index}", "category": "complete_single", "outcome": "done",
                "task_success": index < successes, "wrong_actions": 0} for index in range(total)]
    return {"splits": {"stress": {"records": records}}}


def test_help_lists_every_command(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["--help"])
    assert exit_info.value.code == 0
    out = capsys.readouterr().out
    for command in ("apps", "doctor", "check", "eval", "calibrate", "teacher", "export", "build-onnx",
                    "gate", "serve", "pipeline", "known-cases"):
        assert command in out


def test_unknown_flag_is_a_usage_error():
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["apps", "--nope"])
    assert exit_info.value.code == 2


def test_apps_json_lists_todo_and_table_with_tools(capsys):
    assert cli.main(["apps", "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    apps = {app["name"]: app for app in payload["apps"]}
    assert {"todo", "table"} <= set(apps)
    assert {"name": "add_task", "risk": "add"} in apps["todo"]["tools"]
    assert "oracle" in payload["backends"]


def test_doctor_reports_missing_artifact_files(tmp_path, capsys):
    (tmp_path / "model.onnx").write_bytes(b"x")
    assert cli.main(["doctor", "--model", str(tmp_path), "--backend", "crivo-onnx", "--json"]) == 1
    problems = json.loads(capsys.readouterr().out)["model"]["problems"]
    assert "missing model.onnx.data" in problems
    assert "missing model.onnx" not in problems


def test_check_passes_dev_and_table_datasets(tmp_path):
    out = tmp_path / "check.json"
    assert cli.main(["check", "--file", str(DEV), "--out", str(out)]) == 0
    assert cli.main(["check", "--app", "table", "--file", str(TABLE)]) == 0
    report = json.loads(out.read_text())
    assert report["passed"] is True
    assert report["files"][0]["oracle"] == {"total": 50, "task_successes": 50, "wrong_actions": 0,
                                            "failed_ids": []}


def test_check_fails_on_a_call_the_app_does_not_offer(tmp_path, capsys):
    dataset = json.loads(DEV.read_text())
    dataset["requests"][0]["expected_calls"][0]["tool"] = "launch_rocket"
    bad = _write(tmp_path / "bad.json", dataset)
    assert cli.main(["check", "--file", str(bad), "--json"]) == 1
    result = json.loads(capsys.readouterr().out)["files"][0]
    assert result["valid"] is False
    assert "launch_rocket" in result["error"]


def test_eval_oracle_writes_report_with_split(tmp_path):
    out = tmp_path / "eval.json"
    assert cli.main(["eval", "--file", str(DEV), "--split", "dev", "--out", str(out)]) == 0
    report = json.loads(out.read_text())
    assert (report["split"], report["backend"], report["total"], report["task_successes"]) == (
        "dev", "oracle", 50, 50)
    assert report["wrong_actions"] == 0


def test_eval_refuses_heldout_paths(tmp_path, capsys):
    sealed = tmp_path / "heldout" / "requests.json"
    assert cli.main(["eval", "--file", str(sealed)]) == 1
    assert "heldout" in capsys.readouterr().err


def test_export_writes_decision_examples(tmp_path):
    out = tmp_path / "examples.jsonl"
    assert cli.main(["export", "--app", "table", "--file", str(TABLE), "--out", str(out)]) == 0
    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows
    assert all("question" in row for row in rows)


def test_teacher_print_prompt_names_the_app_tools(capsys):
    assert cli.main(["teacher", "--app", "table", "--print-prompt", "--count", "3"]) == 0
    assert "set_cell" in capsys.readouterr().out


def test_build_onnx_dry_run_prints_command_and_runs_nothing(monkeypatch, capsys):
    monkeypatch.setattr(cli.subprocess, "run", lambda *a, **k: pytest.fail("dry run must not execute"))
    assert cli.main(["build-onnx", "--family", "laya", "--checkpoint", "ck", "--out", "art",
                     "--keep-work", "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "-m musdk.tools.build_laya_onnx --checkpoint ck --out art --keep-work" in out


def test_build_onnx_writes_checksums_after_a_successful_build(tmp_path, monkeypatch):
    out_dir = tmp_path / "art"

    def fake_build(command, check):
        out_dir.mkdir()
        for name in artifacts.ARTIFACT_LAYOUTS["crivo-onnx"]:
            (out_dir / name).write_text(name)
        return cli.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(cli.subprocess, "run", fake_build)
    assert cli.main(["build-onnx", "--family", "crivo", "--checkpoint", "ck", "--out", str(out_dir)]) == 0
    assert artifacts.verify_checksums(out_dir) == []


def test_build_onnx_excludes_preexisting_stale_files_from_checksums(tmp_path, monkeypatch, capsys):
    out_dir = tmp_path / "art"
    out_dir.mkdir()
    (out_dir / "stale.bin").write_bytes(b"old")

    def fake_build(command, check):
        for name in artifacts.ARTIFACT_LAYOUTS["crivo-onnx"]:
            (out_dir / name).write_text(name)
        (out_dir / "extra_written.json").write_text("{}")
        return cli.subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(cli.subprocess, "run", fake_build)
    assert cli.main(["build-onnx", "--family", "crivo", "--checkpoint", "ck", "--out", str(out_dir)]) == 0
    recorded = json.loads((out_dir / artifacts.CHECKSUM_FILE).read_text())
    assert set(recorded) == {*artifacts.ARTIFACT_LAYOUTS["crivo-onnx"], "extra_written.json"}
    assert "stale.bin" not in recorded
    assert "stale.bin" in capsys.readouterr().err


def test_gate_passes_a_real_win_and_fails_a_tie(tmp_path, capsys):
    champion = _write(tmp_path / "champion.json", _records_report(5))
    better = _write(tmp_path / "better.json", _records_report(8))
    out = tmp_path / "gate.json"
    assert cli.main(["gate", "--champion", str(champion), "--candidate", str(better), "--out", str(out)]) == 0
    assert json.loads(out.read_text())["passed"] is True
    capsys.readouterr()
    assert cli.main(["gate", "--champion", str(champion), "--candidate", str(champion)]) == 1
    out = capsys.readouterr().out
    assert out.startswith("FAIL")
    assert "no primary split improves" in out


def test_serve_builds_the_agent_from_web_flags(monkeypatch):
    launched = {}
    monkeypatch.setattr(
        cli, "launch_web",
        lambda agent, session, launch_kwargs=None: launched.update(
            agent=agent, session=session, launch_kwargs=launch_kwargs),
    )
    assert cli.main(["serve", "--app", "table", "--lexical"]) == 0
    reasoning = launched["agent"]
    assert isinstance(reasoning, ReasoningAgent)
    assert isinstance(reasoning.agent.backend, LexicalBackend)
    assert reasoning.app.name == "table"
    assert launched["launch_kwargs"] == {"server_name": "127.0.0.1"}

    assert cli.main(["serve", "table", "--lexical", "--no-reasoning"]) == 0
    agent = launched["agent"]
    assert isinstance(agent, Agent)
    assert isinstance(agent.backend, LexicalBackend)
    assert agent.app.name == "table"


def test_serve_forwards_host_and_port_to_gradio_launch(monkeypatch):
    captured = {}

    class FakePage:
        def launch(self, **kwargs):
            captured["page_launch"] = kwargs

    class FakeThemes:
        @staticmethod
        def Default(**kwargs):
            return ("theme", kwargs)

    fake_gradio = type("FakeGradio", (), {"themes": FakeThemes})
    from musdk.runtime import web

    monkeypatch.setitem(sys.modules, "gradio", fake_gradio)
    monkeypatch.setattr(web, "build", lambda agent, session_file: FakePage())

    assert cli.main(["serve", "--lexical", "--host", "0.0.0.0", "--port", "8080"]) == 0
    assert captured["page_launch"]["server_name"] == "0.0.0.0"
    assert captured["page_launch"]["server_port"] == 8080
    assert "theme" in captured["page_launch"]

    captured.clear()
    cli.launch_web(object(), None)
    assert list(captured["page_launch"]) == ["theme"]


def test_model_registry_checksums_detect_changes(tmp_path):
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "tokenizer.json").write_text("{}")
    (tmp_path / "model.onnx").write_bytes(b"graph")
    artifacts.write_checksums(tmp_path)
    assert set(json.loads((tmp_path / "checksums.json").read_text())) == {"model.onnx", "tokenizer/tokenizer.json"}
    (tmp_path / "model.onnx").write_bytes(b"other")
    (tmp_path / "extra.bin").write_bytes(b"x")
    assert artifacts.verify_checksums(tmp_path) == ["unlisted file extra.bin", "checksum mismatch model.onnx"]


def _recipe(tmp_path: Path, **sections: object) -> Path:
    recipe = {"name": "t", "app": "todo", "workdir": str(tmp_path / "run"), "backend": "lexical",
              "eval": {"splits": {"stress": str(DEV)}}, **sections}
    return _write(tmp_path / "recipe.json", recipe)


def test_pipeline_runs_stages_in_order_and_records_provenance(tmp_path):
    champion = _write(tmp_path / "champion.json", {"splits": {"stress": {"records": []}}})
    recipe = _recipe(tmp_path, export={"files": [str(DEV)], "out": str(tmp_path / "run" / "ex.jsonl")},
                     gate={"champion": str(champion)})
    assert cli.main(["pipeline", "--recipe", str(recipe), "--skip", "gate"]) == 0
    provenance = json.loads((tmp_path / "run" / "provenance.json").read_text())
    stages = {stage["name"]: stage for stage in provenance["stages"]}
    assert [stage["name"] for stage in provenance["stages"]] == list(pipeline.STAGES)
    assert provenance["status"] == "ok"
    assert stages["check"]["metrics"][str(DEV)]["task_successes"] == 50
    assert stages["export"]["metrics"]["examples"] > 0
    assert stages["eval"]["metrics"]["stress"]["total"] == 50
    assert stages["eval"]["commands"][0].startswith("musdk eval --app todo")
    assert (stages["gate"]["status"], stages["gate"]["error"]) == ("skipped", "not selected")
    assert (stages["train"]["status"], stages["train"]["error"]) == ("skipped", "not configured")
    assert provenance["inputs"][str(DEV)] == artifacts.sha256_file(DEV)


def test_pipeline_stops_at_the_first_failed_stage(tmp_path):
    recipe = _recipe(tmp_path, train={"command": [sys.executable, "-c", "raise SystemExit(3)"]})
    assert cli.main(["pipeline", "--recipe", str(recipe)]) == 1
    stages = {stage["name"]: stage for stage in
              json.loads((tmp_path / "run" / "provenance.json").read_text())["stages"]}
    assert stages["check"]["status"] == "ok"
    assert stages["train"]["status"] == "failed"
    assert "exit code 3" in stages["train"]["error"]
    assert stages["eval"]["status"] == "not run"


def test_pipeline_dry_run_prints_commands_and_writes_nothing(tmp_path, capsys):
    recipe = _recipe(tmp_path, onnx={"family": "laya", "checkpoint": "ck", "out": "art"})
    assert cli.main(["pipeline", "--recipe", str(recipe), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "[build-onnx] musdk build-onnx --family laya --checkpoint ck --out art" in out
    assert not (tmp_path / "run").exists()


def test_pipeline_rejects_sealed_test_paths_and_unknown_stages(tmp_path, capsys):
    heldout = _recipe(tmp_path, calibrate={"file": "heldout/requests.json"})
    assert cli.main(["pipeline", "--recipe", str(heldout)]) == 1
    assert "heldout" in capsys.readouterr().err
    recipe = _recipe(tmp_path)
    assert cli.main(["pipeline", "--recipe", str(recipe), "--only", "evaluate"]) == 1
    assert "unknown stage" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()
    assert cli.main(["pipeline", "--recipe", str(recipe), "--skip", "evaluate"]) == 1
    assert "unknown stage" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def test_pipeline_reports_a_missing_recipe_key_before_running(tmp_path, capsys):
    recipe = _recipe(tmp_path, export={"files": [str(DEV)]})
    assert cli.main(["pipeline", "--recipe", str(recipe)]) == 1
    assert "stage 'export' is missing recipe key 'out'" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


def _missing_dependency(*_args, **_kwargs):
    raise ImportError("No module named 'onnxruntime'")


def test_eval_and_calibrate_report_a_missing_backend_dependency(monkeypatch, capsys):
    from musdk import eval as eval_module
    from musdk.backends import registry as backend_registry

    monkeypatch.setattr(eval_module, "build_backend", _missing_dependency)
    monkeypatch.setattr(backend_registry, "build_backend", _missing_dependency)
    assert cli.main(["eval", "--file", str(DEV), "--backend", "laya-onnx", "--model", "m"]) == 1
    assert "No module named 'onnxruntime'" in capsys.readouterr().err
    assert cli.main(["calibrate", "--file", str(DEV), "--backend", "laya-onnx", "--model", "m"]) == 1
    assert "No module named 'onnxruntime'" in capsys.readouterr().err


def test_serve_reports_a_missing_backend_dependency(monkeypatch, capsys):
    from musdk.runtime import web

    monkeypatch.setattr(web, "prepare_agent", _missing_dependency)
    assert cli.main(["serve", "--lexical"]) == 1
    assert "No module named 'onnxruntime'" in capsys.readouterr().err


def test_doctor_rejects_an_unknown_artifact_layout(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["doctor", "--model", ".", "--backend", "foo"])
    assert exit_info.value.code == 2
    assert "invalid choice: 'foo'" in capsys.readouterr().err


@pytest.mark.parametrize("error", [ImportError("No module named 'torch'"), RuntimeError("boom")])
def test_pipeline_records_an_unexpected_stage_error_in_provenance(tmp_path, monkeypatch, error):
    def fail(stage, command):
        raise error

    monkeypatch.setattr(pipeline, "_run_command", fail)
    assert cli.main(["pipeline", "--recipe", str(_recipe(tmp_path))]) == 1
    provenance = json.loads((tmp_path / "run" / "provenance.json").read_text())
    stages = {stage["name"]: stage for stage in provenance["stages"]}
    assert provenance["status"] == "failed"
    assert stages["check"] == {**stages["check"], "status": "failed",
                               "error": f"{type(error).__name__}: {error}"}
    assert stages["eval"]["status"] == "not run"


def test_known_cases_forwards_app_files_and_out_to_the_builder(tmp_path, monkeypatch):
    calls = []
    builder = type("Builder", (), {"main": staticmethod(lambda argv: calls.append(argv) or 0)})
    monkeypatch.setattr(build_known_cases, "main", builder.main)
    out = tmp_path / "known.json"
    assert cli.main(["known-cases", "--app", "table", "--file", str(TABLE), "--out", str(out)]) == 0
    assert calls == [["--app", "table", "--out", str(out), str(TABLE)]]


def test_known_cases_refuses_heldout_paths(monkeypatch, capsys):
    monkeypatch.setattr(build_known_cases, "main", lambda argv: pytest.fail("builder must not run"))
    assert cli.main(["known-cases", "--file", "heldout/requests.json", "--out", "known.json"]) == 1
    assert "heldout" in capsys.readouterr().err


def test_pipeline_stage_order_puts_the_training_stages_between_export_and_calibrate():
    assert pipeline.STAGES == ("check", "export", "known-cases", "mix", "rows", "train", "calibrate", "eval",
                               "gate", "build-onnx")


def _adapter_recipe(tmp_path: Path, adapter: str, **sections: object) -> Path:
    defaults = {"known_cases": {"files": [str(DEV)], "out": "known.json"},
                "mix": {"input": "ex.jsonl", "out": "mix.jsonl", "options": ["--seed", "1"]},
                "rows": {"input": "mix.jsonl", "out_dir": "rows", "val_fraction": 0.2},
                "train": {"data": "rows", "base": "base", "out": "ck"},
                "onnx": {"checkpoint": "ck", "out": "art"}}
    return _recipe(tmp_path, model_adapter=adapter, **{**defaults, **sections})


def test_pipeline_dry_run_prints_adapter_commands_in_stage_order(tmp_path, capsys):
    assert cli.main(["pipeline", "--recipe", str(_adapter_recipe(tmp_path, "laya")), "--dry-run"]) == 0
    lines = [line for line in capsys.readouterr().out.splitlines() if line.startswith("[")]
    assert [line.split("]")[0] for line in lines] == [
        "[check", "[known-cases", "[mix", "[rows", "[train", "[eval", "[build-onnx"]
    by_stage = {line.split("]")[0][1:]: line for line in lines}
    assert f"musdk known-cases --app todo --file {DEV} --out known.json" in by_stage["known-cases"]
    assert "-m musdk.tools.build_training_mix ex.jsonl --out mix.jsonl --seed 1" in by_stage["mix"]
    assert "-m musdk.tools.export_laya_training --input mix.jsonl --out-dir rows --val-fraction 0.2" in by_stage["rows"]
    assert "-m musdk.tools.finetune_laya --data rows --base base --out ck" in by_stage["train"]
    assert "musdk build-onnx --family laya --checkpoint ck --out art" in by_stage["build-onnx"]


def test_pipeline_only_and_skip_select_known_cases(tmp_path, capsys):
    recipe = _adapter_recipe(tmp_path, "laya")
    assert cli.main(["pipeline", "--recipe", str(recipe), "--dry-run", "--only", "known-cases"]) == 0
    assert capsys.readouterr().out.count("[known-cases]") == 1
    assert cli.main(["pipeline", "--recipe", str(recipe), "--dry-run", "--skip", "known-cases,check"]) == 0
    assert "[known-cases]" not in capsys.readouterr().out


def test_pipeline_records_a_crivo_train_without_a_command_as_failed(tmp_path, capsys):
    recipe = _adapter_recipe(tmp_path, "crivo", train={"out": "ck"})
    assert cli.main(["pipeline", "--recipe", str(recipe), "--skip", "known-cases,mix,rows"]) == 1
    provenance = json.loads((tmp_path / "run" / "provenance.json").read_text())
    stages = {stage["name"]: stage for stage in provenance["stages"]}
    assert provenance["model_adapter"] == "crivo"
    assert stages["train"]["status"] == "failed"
    assert "train.command" in stages["train"]["error"]
    assert stages["check"]["status"] == "not run"
    assert stages["eval"]["status"] == "not run"
    assert not (tmp_path / "run" / "check.json").exists()
    assert cli.main(["pipeline", "--recipe", str(recipe), "--dry-run"]) == 1
    assert "train.command" in capsys.readouterr().err


def test_pipeline_provenance_hashes_the_training_inputs(tmp_path):
    ex, rows_input = tmp_path / "ex.jsonl", tmp_path / "mix.jsonl"
    ex.write_text("{}\n")
    rows_input.write_text("[]\n")
    recipe = _recipe(tmp_path, model_adapter="laya", mix={"input": str(ex), "out": str(rows_input)},
                     rows={"input": str(rows_input), "out_dir": "rows"})
    assert cli.main(["pipeline", "--recipe", str(recipe), "--only", "check"]) == 0
    inputs = json.loads((tmp_path / "run" / "provenance.json").read_text())["inputs"]
    assert inputs[str(ex)] == artifacts.sha256_file(ex)
    assert inputs[str(rows_input)] == artifacts.sha256_file(rows_input)


def test_pipeline_keeps_the_legacy_train_command_and_onnx_family(tmp_path, capsys):
    recipe = _recipe(tmp_path, train={"command": ["echo", "hi"]},
                     onnx={"family": "crivo", "checkpoint": "ck", "out": "art"})
    assert cli.main(["pipeline", "--recipe", str(recipe), "--dry-run"]) == 0
    out = capsys.readouterr().out
    assert "[train] echo hi" in out
    assert "musdk build-onnx --family crivo --checkpoint ck --out art" in out


def test_serve_without_the_demo_extra_names_the_extra(monkeypatch, capsys):
    def no_gradio(agent, session_file, launch_kwargs=None):
        raise ModuleNotFoundError("No module named 'gradio'")

    monkeypatch.setattr(cli, "launch_web", no_gradio)
    assert cli.main(["serve", "--lexical"]) == 1
    assert "musdk-ai[demo]" in capsys.readouterr().err


# doctor, models, plugins, heldout guards and the other CLI fixes


def _run_cli(*argv: str, env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-m", "musdk.cli", *argv], capture_output=True, text=True,
                          env={**os.environ, **(env or {})}, check=False)


def test_doctor_lists_the_backend_packages(capsys):
    cli.main(["doctor", "--json"])
    packages = json.loads(capsys.readouterr().out)["packages"]
    assert {"onnxscript", "huggingface_hub", "laya", "gliner2"} <= set(packages)


def test_doctor_fails_when_a_bundled_resource_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(cli, "RESOURCE_DIRS", {**RESOURCE_DIRS, "recipes": tmp_path / "gone"})
    assert cli.main(["doctor"]) == 1
    out = capsys.readouterr().out
    assert "recipes MISSING" in out
    assert "missing resource directory recipes" in out


def test_doctor_backend_without_model_reports_its_layout(capsys):
    assert cli.main(["doctor", "--backend", "crivo-onnx", "--json"]) == 0
    backend = json.loads(capsys.readouterr().out)["backend"]
    assert backend["registered"] is True
    assert "model.onnx" in backend["artifact_layout"]
    assert cli.main(["doctor", "--backend", "lexical"]) == 0
    assert "backend lexical: registered, no artifact layout" in capsys.readouterr().out


def test_doctor_accepts_a_plugin_backend_without_an_artifact_layout(monkeypatch, capsys, tmp_path):
    from musdk.backends import registry as backend_registry

    monkeypatch.setitem(backend_registry._PLUGINS, "plug", lambda path, **kwargs: None)
    assert cli.main(["doctor", "--backend", "plug", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["backend"] == {"name": "plug", "registered": True,
                                                              "artifact_layout": None}
    assert cli.main(["doctor", "--model", str(tmp_path), "--backend", "plug", "--json"]) == 0
    model = json.loads(capsys.readouterr().out)["model"]
    assert model["problems"] == []
    assert "no artifact layout" in model["warnings"][0]


def test_doctor_verify_infers_the_layout_from_the_files(tmp_path, capsys):
    for name in artifacts.ARTIFACT_LAYOUTS["crivo-onnx"]:
        (tmp_path / name).write_text(name)
    artifacts.write_checksums(tmp_path)
    assert cli.main(["doctor", "--model", str(tmp_path), "--verify", "--json"]) == 0
    model = json.loads(capsys.readouterr().out)["model"]
    assert (model["backend"], model["warnings"]) == ("crivo-onnx", [])


def test_doctor_verify_warns_when_the_layout_cannot_be_inferred(tmp_path, capsys):
    (tmp_path / "tokenizer.json").write_text("{}")
    artifacts.write_checksums(tmp_path)
    assert cli.main(["doctor", "--model", str(tmp_path), "--verify", "--json"]) == 0
    warnings = json.loads(capsys.readouterr().out)["model"]["warnings"]
    assert "could not be inferred" in warnings[0]


def test_models_list_shows_description_and_license_note(capsys):
    assert cli.main(["models", "list", "--json"]) == 0
    entries = json.loads(capsys.readouterr().out)
    assert all(entry["description"] and "license_note" in entry for entry in entries)
    assert cli.main(["models", "list"]) == 0
    out = capsys.readouterr().out
    assert entries[0]["description"] in out
    assert f"license note: {entries[0]['license_note']}" in out


def test_models_fetch_hint_uses_manifest_app_scope(monkeypatch, tmp_path, capsys):
    from types import SimpleNamespace

    from musdk.models import manifest

    scoped = SimpleNamespace(
        name="notes-v1", family="crivo", backend="crivo-onnx", description="General starter",
        license="Apache-2.0", license_note="Apache-2.0.", calibration="notes.json", app="notes",
    )
    general = SimpleNamespace(
        name="base-v1", family="crivo", backend="crivo-onnx", description="Base model mentioning todo in text",
        license="Apache-2.0", license_note="", calibration=None, app=None,
    )
    entries = {scoped.name: scoped, general.name: general}
    monkeypatch.setattr(manifest, "get_entry", lambda name: entries[name])
    monkeypatch.setattr(manifest, "fetch", lambda *args: tmp_path)

    assert cli.main(["models", "fetch", scoped.name]) == 0
    out = capsys.readouterr().out
    assert "use it: musdk serve notes --model notes-v1" in out
    assert "note: this model and calibration are fitted for the notes app only" in out
    assert cli.main(["models", "fetch", scoped.name, "--json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["path"] == str(tmp_path)
    assert payload["use_it"].startswith("musdk serve notes --model notes-v1")
    assert payload["license_note"]

    assert cli.main(["models", "fetch", general.name]) == 0
    out = capsys.readouterr().out
    assert "use it: musdk serve --model crivo-base" in out
    assert "notes" not in out
    assert "note:" not in out


def test_models_path_json(monkeypatch, tmp_path, capsys):
    from musdk.models import manifest

    name = next(iter(manifest.load_manifest()))
    monkeypatch.setattr(manifest, "is_installed", lambda _name: True)
    monkeypatch.setattr(manifest, "model_dir", lambda _name: tmp_path)
    assert cli.main(["models", "path", name, "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == {"name": name, "path": str(tmp_path), "installed": True}


@pytest.mark.parametrize(("variable", "group"), [("MUSDK_APPS", "app"), ("MUSDK_BACKENDS", "backend"),
                                                 ("MUSDK_MODELS", "model")])
def test_a_broken_plugin_leaves_version_help_and_doctor_working(tmp_path, variable, group):
    (tmp_path / f"broken_{group}.py").write_text("def oops(:\n")
    env = {variable: f"broken_{group}", "PYTHONPATH": str(tmp_path)}
    assert _run_cli("--version", env=env).returncode == 0
    assert _run_cli("--help", env=env).returncode == 0
    doctor = _run_cli("doctor", env=env)
    assert doctor.returncode == 1
    assert "Traceback" not in doctor.stderr
    assert f"broken_{group}" in doctor.stdout and variable in doctor.stdout
    apps = _run_cli("apps", env=env)
    assert apps.returncode == 1
    assert "Traceback" not in apps.stderr
    assert apps.stderr.startswith("error: ")
    assert f"broken_{group}" in apps.stderr and variable in apps.stderr


@pytest.mark.parametrize("flag", ["--calibration", "--known-cases"])
def test_eval_refuses_heldout_calibration_and_known_cases(flag, capsys):
    assert cli.main(["eval", "--file", str(DEV), flag, "heldout/x.json"]) == 1
    assert "refusing heldout path" in capsys.readouterr().err


def test_serve_refuses_a_heldout_session_file(monkeypatch, capsys):
    monkeypatch.setattr(cli, "launch_web", lambda *a: pytest.fail("must not launch"))
    assert cli.main(["serve", "--lexical", "--session-file", "heldout/session.json"]) == 1
    assert "refusing heldout path" in capsys.readouterr().err


def test_export_and_teacher_report_heldout_paths_cleanly(tmp_path, capsys):
    assert cli.main(["export", "--file", "heldout/requests.json", "--out", str(tmp_path / "o.jsonl")]) == 1
    assert capsys.readouterr().err.startswith("error: refusing heldout path")
    assert cli.main(["teacher", "--validate", "heldout/requests.json"]) == 1
    assert capsys.readouterr().err.startswith("error: refusing heldout path")


def _fold_setup(tmp_path: Path) -> tuple[Path, Path]:
    from musdk.eval import folds

    dataset = json.loads(DEV.read_text())
    folds_path = _write(tmp_path / "folds.json",
                        {"seed": 0, "assignments": folds.assign_folds(dataset).assignments})
    return _write(tmp_path / "dev.json", dataset), folds_path


def test_calibrate_fits_on_one_fold_only(tmp_path, capsys):
    dev, folds_path = _fold_setup(tmp_path)
    assert cli.main(["calibrate", "--file", str(dev), "--backend", "lexical", "--json"]) == 0
    everything = json.loads(capsys.readouterr().out)
    assert cli.main(["calibrate", "--file", str(dev), "--backend", "lexical", "--folds", str(folds_path),
                     "--fold", "tuning", "--json"]) == 0
    tuning = json.loads(capsys.readouterr().out)
    assert (tuning["folds"], tuning["fold"]) == (str(folds_path), "tuning")
    assert 0 < tuning["pairs"] < everything["pairs"]


def test_calibrate_fold_needs_a_fold_map_and_refuses_a_heldout_one(tmp_path, capsys):
    assert cli.main(["calibrate", "--file", str(DEV), "--backend", "lexical", "--fold", "tuning"]) == 2
    assert "--fold needs --folds" in capsys.readouterr().err
    assert cli.main(["calibrate", "--file", str(DEV), "--backend", "lexical",
                     "--folds", "heldout/folds.json"]) == 1
    assert "refusing heldout path" in capsys.readouterr().err


def test_calibrate_prints_why_records_were_skipped(monkeypatch, capsys):
    from musdk.eval import calibration as cal

    monkeypatch.setattr(cal, "collect_calibration_pairs",
                        lambda *a, **k: cal.CalibrationPairs([], ["r-1: oracle replay failed: boom"]))
    assert cli.main(["calibrate", "--file", str(DEV), "--backend", "lexical"]) == 1
    err = capsys.readouterr().err
    assert "no calibration pairs collected" in err
    assert "r-1: oracle replay failed: boom" in err


def test_calibrate_exits_1_when_the_wrong_action_budget_is_infeasible(tmp_path, monkeypatch, capsys):
    from musdk.eval import calibration as cal

    infeasible = cal.ThresholdResult({risk: 0.99 for risk in cal.RISKS}, 0.5, 3, 0.1, {}, False, 0)
    monkeypatch.setattr(cal, "fit_risk_thresholds", lambda *a, **k: infeasible)
    out = tmp_path / "cal.json"
    assert cli.main(["calibrate", "--file", str(DEV), "--backend", "lexical", "--max-wrong-actions", "0",
                     "--out", str(out)]) == 1
    assert "infeasible" in capsys.readouterr().err
    assert json.loads(out.read_text())["feasible"] is False
    assert cli.main(["calibrate", "--file", str(DEV), "--backend", "lexical"]) == 0


@pytest.mark.parametrize("only", ["", ",", " , "])
def test_pipeline_rejects_an_empty_only_list(tmp_path, only, capsys):
    assert cli.main(["pipeline", "--recipe", str(_recipe(tmp_path)), "--only", only]) == 2
    assert "--only needs at least one stage" in capsys.readouterr().err
    assert not (tmp_path / "run").exists()


@pytest.mark.parametrize(("module", "extra"), [
    ("onnxruntime", "model"), ("torch", "onnx"), ("onnxscript", "onnx"),
    ("huggingface_hub", "onnx"), ("gradio", "demo"), ("laya", "laya"), ("gliner2", "gliner2"),
])
def test_import_errors_name_the_extra_to_install(module, extra):
    error = ModuleNotFoundError(f"No module named '{module}'", name=module)
    assert f"pip install 'musdk-ai[{extra}]'" in cli._import_error_text(error)
    assert cli._import_error_text(ImportError("cannot import name x")) == "cannot import name x"


def test_eval_missing_dependency_hint_names_the_extra(monkeypatch, capsys):
    from musdk import eval as eval_module

    monkeypatch.setattr(eval_module, "build_backend", _missing_dependency)
    assert cli.main(["eval", "--file", str(DEV), "--backend", "laya-onnx", "--model", "m"]) == 1
    assert "musdk-ai[model]" in capsys.readouterr().err


def test_build_onnx_reports_a_missing_python_interpreter(tmp_path, capsys):
    assert cli.main(["build-onnx", "--family", "laya", "--checkpoint", "ck", "--out", str(tmp_path / "art"),
                     "--python", str(tmp_path / "no-such-python")]) == 1
    assert "error: could not run" in capsys.readouterr().err


def test_build_onnx_rejects_a_block_size_of_zero(capsys):
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["build-onnx", "--family", "crivo", "--checkpoint", "ck", "--out", "art", "--block-size", "0",
                  "--dry-run"])
    assert exit_info.value.code == 2
    assert "greater than 0" in capsys.readouterr().err


def test_gate_records_the_resolved_mode(tmp_path):
    champion = _write(tmp_path / "champion.json", _records_report(5))
    out = tmp_path / "gate.json"
    cli.main(["gate", "--champion", str(champion), "--candidate", str(champion), "--max-accuracy-drop", "1",
              "--out", str(out)])
    assert json.loads(out.read_text())["mode"] == "compression"
    cli.main(["gate", "--champion", str(champion), "--candidate", str(champion), "--out", str(out)])
    assert json.loads(out.read_text())["mode"] == "strict"


def test_check_prints_why_an_oracle_record_failed(tmp_path, monkeypatch, capsys):
    from musdk import eval as eval_module

    failed = {"id": "r-7", "task_success": False, "expected_outcome": "done", "outcome": "ask",
              "reason": "needs a due date", "wrong_actions": 1}
    ok = {"id": "r-8", "task_success": True, "expected_outcome": "done", "outcome": "done", "reason": "",
          "wrong_actions": 0}
    report = {"total": 2, "task_successes": 1, "wrong_actions": 1, "records": [failed, ok]}
    monkeypatch.setattr(eval_module, "evaluate_dataset", lambda *a, **k: report)
    assert cli.main(["check", "--file", str(DEV)]) == 1
    assert "r-7: expected done, got ask (needs a due date), 1 wrong actions" in capsys.readouterr().out
    assert cli.main(["check", "--file", str(DEV), "--json"]) == 1
    oracle = json.loads(capsys.readouterr().out)["files"][0]["oracle"]
    assert list(oracle["failed_reasons"]) == ["r-7"]


# streamlined commands: aliases, bundled defaults, shortcuts


@pytest.fixture
def installed(tmp_path, monkeypatch):
    """Pretend the named manifest models are installed in a temporary cache."""
    from musdk.models import manifest

    names: set[str] = set()
    monkeypatch.setenv("MUSDK_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(manifest, "is_installed", lambda name, cache_dir=None: name in names)
    return tmp_path / "cache" / "models", names


LAYA = "laya-v2-pruned2-onnx-int8"


def test_models_list_includes_aliases_and_fetch_path_accept_aliases(monkeypatch, tmp_path, capsys, installed):
    from musdk.models import manifest

    assert cli.main(["models", "list", "--json"]) == 0
    aliases = {entry["name"]: entry["alias"] for entry in json.loads(capsys.readouterr().out)}
    assert aliases[LAYA] == "laya-v2"
    assert cli.main(["models", "list"]) == 0
    assert "alias laya-v2" in capsys.readouterr().out

    fetched = []
    monkeypatch.setattr(manifest, "fetch", lambda name, source, force: fetched.append(name) or tmp_path)
    assert cli.main(["models", "fetch", "laya-v2", "--from", "archive.tar.gz"]) == 0
    assert fetched == [LAYA]
    assert f"installed {LAYA} at" in capsys.readouterr().out

    _, names = installed
    names.add(LAYA)
    monkeypatch.setattr(manifest, "model_dir", lambda name, cache_dir=None: tmp_path)
    assert cli.main(["models", "path", "laya", "--app", "todo", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["name"] == LAYA

    assert cli.main(["models", "fetch", "laya"]) == 1
    err = capsys.readouterr().err
    assert "laya-v2" in err
    assert "--app" in err


def test_doctor_resolves_model_alias(monkeypatch, tmp_path, capsys):
    from musdk.models import manifest

    monkeypatch.setattr(manifest, "model_dir", lambda name, cache_dir=None: tmp_path / name)
    assert cli.main(["doctor", "--model", "laya-v2", "--json"]) == 1
    report = json.loads(capsys.readouterr().out)["model"]
    assert (report["path"], report["backend"]) == (str(tmp_path / LAYA), "laya-onnx")
    assert cli.main(["doctor", "--model", "laya", "--app", "todo", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["model"]["path"] == str(tmp_path / LAYA)
    assert cli.main(["doctor", "--model", "laya", "--json"]) == 1
    problems = json.loads(capsys.readouterr().out)["model"]["problems"]
    assert any("--app" in problem for problem in problems)


def test_check_defaults_to_bundled_datasets_and_accepts_positional_app_and_split(monkeypatch, capsys):
    seen = []
    real = cli.check_file

    def spy(path, app, today=None, lexical=False):
        result = real(path, app, today, lexical)
        seen.append((app, Path(result["file"])))
        return result

    monkeypatch.setattr(cli, "check_file", spy)
    data = RESOURCE_DIRS["data"]
    assert cli.main(["check"]) == 0
    assert seen == [("todo", data / "todo/dev/requests.json"), ("todo", data / "todo/stress/requests.json")]
    seen.clear()
    assert cli.main(["check", "table"]) == 0
    assert seen == [("table", TABLE)]
    seen.clear()
    assert cli.main(["check", "--file", "dev"]) == 0
    assert seen == [("todo", DEV)]
    assert cli.main(["check", "--file", "heldout/x.json", "--json"]) == 1
    assert "heldout" in capsys.readouterr().out
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["check", "table", "--app", "todo"])
    assert exit_info.value.code == 2


def test_eval_defaults_file_resolves_split_and_auto_wires_manifest_model(monkeypatch, capsys, installed):
    from musdk import eval as eval_module

    assert cli.main(["eval", "table", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert (report["app"], report["backend"]) == ("table", "oracle")
    assert report["dataset"].endswith("table/requests.json")
    assert report["total"] == report["task_successes"] > 0
    assert cli.main(["eval", "--file", "stress", "--json"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["dataset"].endswith("todo/stress/requests.json")

    cache, names = installed
    names.add(LAYA)
    calls = []

    def fake_evaluate(dataset, backend, today, model_path, **kwargs):
        calls.append((backend, model_path, kwargs["calibration"], kwargs["app"]))
        return {"total": 0}

    monkeypatch.setattr(eval_module, "evaluate_dataset", fake_evaluate)
    assert cli.main(["eval", "--model", "laya", "--file", "dev", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["calibration"].endswith("laya-v2.json")
    backend, model_path, calibration, app = calls[-1]
    assert (backend, model_path, app) == ("laya-onnx", str(cache / LAYA), "todo")
    assert calibration

    assert cli.main(["eval", "--model", "laya", "--no-calibration", "--json"]) == 0
    assert calls[-1][2] is None
    capsys.readouterr()

    assert cli.main(["eval", "--app", "table", "--model", "laya-v2", "--json"]) == 0
    captured = capsys.readouterr()
    assert "todo" in captured.err
    assert calls[-1][2] is None
    assert calls[-1][3] == "table"


def test_calibrate_accepts_default_file_and_manifest_model_without_backend(monkeypatch, capsys, installed):
    from musdk.backends import registry as backend_registry

    built = []

    def fake_build(backend, model):
        built.append((backend, model))
        raise ImportError("stop here")

    monkeypatch.setattr(backend_registry, "build_backend", fake_build)
    cache, names = installed
    names.add(LAYA)
    assert cli.main(["calibrate", "--model", "laya"]) == 1
    assert built == [("laya-onnx", str(cache / LAYA))]
    assert cli.main(["calibrate"]) == 2
    assert "--backend" in capsys.readouterr().err


def test_pipeline_accepts_positional_recipe_and_bundled_name(capsys):
    assert cli.main(["pipeline", "todo-smoke", "--dry-run"]) == 0
    assert cli.main(["pipeline", "--recipe", "todo-smoke", "--dry-run"]) == 0
    assert cli.main(["pipeline", "todo-smoke", "--recipe", "todo-smoke", "--dry-run"]) == 0
    capsys.readouterr()
    assert cli.main(["pipeline", "heldout/r.json"]) == 1
    assert "heldout" in capsys.readouterr().err
    assert cli.main(["pipeline"]) == 2
    assert cli.main(["pipeline", "todo-smoke", "--recipe", "table-smoke"]) == 2


def test_serve_prints_startup_summary_and_warnings(monkeypatch, capsys):
    monkeypatch.setattr(cli, "launch_web", lambda *args, **kwargs: None)
    assert cli.main(["serve", "table", "--lexical"]) == 0
    out = capsys.readouterr().out
    assert "app: table" in out
    assert "lexical" in out

    from musdk.runtime import web

    monkeypatch.setattr(web, "prepare_agent", lambda options: object())
    names = {LAYA}
    monkeypatch.setattr(web.manifest, "is_installed", lambda name, cache_dir=None: name in names)
    assert cli.main(["serve", "table", "--model", "laya-v2"]) == 0
    captured = capsys.readouterr()
    assert "warning:" in captured.err
    assert "todo" in captured.err
    assert "model: laya-v2 (laya-onnx)" in captured.out


def test_ui_forwards_to_checkout_script_and_errors_cleanly_when_absent(monkeypatch, tmp_path, capsys):
    script = tmp_path / "app.py"
    script.write_text("calls = []\n\ndef main(argv):\n    calls.append(argv)\n    return 3\n", encoding="utf-8")
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.delitem(sys.modules, "musdk_ui_app", raising=False)
    monkeypatch.setattr(cli, "_find_ui_script", lambda: script)
    try:
        assert cli.main(["ui", "table", "--browser"]) == 3
        assert sys.modules["musdk_ui_app"].calls == [["table", "--browser"]]
    finally:
        sys.modules.pop("musdk_ui_app", None)
    monkeypatch.setattr(cli, "_find_ui_script", lambda: None)
    assert cli.main(["ui", "table"]) == 1
    assert "musdk serve" in capsys.readouterr().err
