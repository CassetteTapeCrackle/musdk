"""musdk CLI, recipe pipeline and artifact checksum tests; no models, network or gradio needed."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from musdk import cli, pipeline
from musdk.backends.lexical import LexicalBackend
from musdk.models import artifacts
from musdk.resources import RESOURCE_DIRS
from musdk.runtime.agent import Agent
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
    monkeypatch.setattr(cli, "launch_web", lambda agent, session: launched.update(agent=agent, session=session))
    assert cli.main(["serve", "--app", "table", "--lexical"]) == 0
    agent = launched["agent"]
    assert isinstance(agent, Agent)
    assert isinstance(agent.backend, LexicalBackend)
    assert agent.app.name == "table"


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
    def no_gradio(agent, session_file):
        raise ModuleNotFoundError("No module named 'gradio'")

    monkeypatch.setattr(cli, "launch_web", no_gradio)
    assert cli.main(["serve", "--lexical"]) == 1
    assert "musdk-ai[demo]" in capsys.readouterr().err
