"""Staged Laya fine-tune runner, dry-run and command wiring on inline row fixtures."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from musdk.tools import finetune_laya_stages as stages


def laya_row(request: str = "mark buy milk as done"):
    return {
        "state": {"app": "todo", "request": request, "app_state": {"tasks": []}},
        "questions": {"q": {
            "type": "choice",
            "instructions": "Which tool should be called next for this request?",
            "criteria": {"complete_task: Mark done": None, "add_task: Add a task": None},
        }},
        "gold": {"q": {"probabilities": {
            "complete_task: Mark done": 1.0, "add_task: Add a task": 0.0,
        }}},
    }


def write_rows(path: Path, count: int) -> None:
    path.write_text(
        "".join(json.dumps(laya_row(f"request {index}")) + "\n" for index in range(count)),
        encoding="utf-8",
    )


def test_dry_run_prints_plan_and_verifies_rows_without_needing_base(tmp_path, capsys):
    stage1 = tmp_path / "stage1.jsonl"
    stage2 = tmp_path / "stage2.jsonl"
    write_rows(stage1, 2)
    write_rows(stage2, 1)
    out = tmp_path / "run"

    code = stages.main([
        "--stage-data", str(stage1),
        "--stage2-data", str(stage2),
        "--base", str(tmp_path / "missing-base"),
        "--out", str(out),
        "--device", "mps",
        "--epochs1", "4",
        "--epochs2", "1",
        "--lr1", "2e-5",
        "--lr2", "1e-5",
        "--dry-run",
    ])

    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["device"] == "mps"
    first, second = plan["stages"]
    assert first["stage"] == 1
    assert first["rows"] == 2
    assert first["base"] == str(tmp_path / "missing-base")
    assert first["out"] == str(out / "stage1")
    assert first["epochs"] == 4
    assert first["encoder_lr"] == 2e-5
    assert first["head_lr"] == 8e-5
    assert second["stage"] == 2
    assert second["rows"] == 1
    assert second["base"] == str(out / "stage1")
    assert second["out"] == str(out / "stage2")
    assert second["epochs"] == 1
    assert second["encoder_lr"] == 1e-5
    assert second["encoder_lr"] < first["encoder_lr"]
    assert second["head_lr"] == 4e-5
    assert not out.exists()


def test_parse_args_defaults_put_stage2_learning_rate_below_stage1(tmp_path):
    args = stages.parse_args([
        "--stage-data", str(tmp_path / "a.jsonl"),
        "--stage2-data", str(tmp_path / "b.jsonl"),
        "--out", str(tmp_path / "out"),
    ])

    assert args.base == Path("models/laya-base")
    assert args.epochs1 == 3
    assert args.epochs2 == 2
    assert args.lr2 < args.lr1


def test_dry_run_rejects_missing_empty_and_malformed_row_files(tmp_path, capsys):
    good = tmp_path / "good.jsonl"
    write_rows(good, 1)
    empty = tmp_path / "empty.jsonl"
    empty.write_text("\n", encoding="utf-8")
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps({"state": {}, "questions": {}, "gold": {}}) + "\n", encoding="utf-8")

    for path, expected in (
        (tmp_path / "missing.jsonl", "not found"),
        (empty, "no rows"),
        (bad, "questions must not be empty"),
    ):
        code = stages.main([
            "--stage-data", str(path),
            "--stage2-data", str(good),
            "--out", str(tmp_path / "out"),
            "--dry-run",
        ])
        assert code == 1
        assert expected in capsys.readouterr().err


def test_parse_args_rejects_heldout_path(tmp_path):
    with pytest.raises(SystemExit):
        stages.parse_args([
            "--stage-data", str(tmp_path / "heldout" / "rows.jsonl"),
            "--stage2-data", str(tmp_path / "b.jsonl"),
            "--out", str(tmp_path / "out"),
        ])


def test_run_calls_finetune_wrapper_twice_with_stage2_continuing_from_stage1(tmp_path, monkeypatch, capsys):
    stage1 = tmp_path / "stage1.jsonl"
    stage2 = tmp_path / "stage2.jsonl"
    write_rows(stage1, 2)
    write_rows(stage2, 1)
    base = tmp_path / "laya-base"
    base.mkdir()
    out = tmp_path / "run"

    commands: list[list[str]] = []

    def fake_run(command, check):
        assert check is False
        commands.append(command)
        Path(command[command.index("--out") + 1]).mkdir(parents=True, exist_ok=True)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(stages.subprocess, "run", fake_run)

    code = stages.main([
        "--stage-data", str(stage1),
        "--stage2-data", str(stage2),
        "--base", str(base),
        "--out", str(out),
        "--device", "mps",
    ])

    assert code == 0
    assert len(commands) == 2
    first, second = commands
    assert first[1:3] == ["-m", stages.FINETUNE_MODULE]
    assert first[first.index("--data") + 1] == str(stage1)
    assert first[first.index("--base") + 1] == str(base)
    assert first[first.index("--out") + 1] == str(out / "stage1")
    assert first[first.index("--device") + 1] == "mps"
    assert second[second.index("--data") + 1] == str(stage2)
    assert second[second.index("--base") + 1] == str(out / "stage1")
    assert second[second.index("--out") + 1] == str(out / "stage2")
    assert float(second[second.index("--encoder-lr") + 1]) < float(
        first[first.index("--encoder-lr") + 1]
    )
    assert f"final checkpoint: {out / 'stage2'}" in capsys.readouterr().out


def test_heldout_rejection_is_case_insensitive_and_covers_every_stage_path(tmp_path):
    paths = {"--stage-data": tmp_path / "a.jsonl", "--stage2-data": tmp_path / "b.jsonl",
             "--base": tmp_path / "base", "--out": tmp_path / "out"}
    for flag, bad in (("--stage-data", "HeldOut/a.jsonl"), ("--stage2-data", "x/Heldout-v2/b.jsonl"),
                      ("--base", "HELDOUT/base"), ("--out", "runs/heldout/out")):
        chosen = {**paths, flag: tmp_path / bad}
        argv = [part for pair in chosen.items() for part in (pair[0], str(pair[1]))]
        with pytest.raises(SystemExit):
            stages.parse_args(argv)


def test_stage_command_keeps_full_learning_rate_precision(tmp_path):
    args = stages.parse_args([
        "--stage-data", str(tmp_path / "a.jsonl"), "--stage2-data", str(tmp_path / "b.jsonl"),
        "--out", str(tmp_path / "out"), "--lr1", "2.123456789e-5", "--lr2", "1.234567891e-6",
    ])
    settings = stages.CommonSettings("cpu", 2, 8, 2, "rlcd", 0, 100, None, None)
    first, second = stages.build_plan(args, 1, 1)
    command = stages.stage_command(first, settings)
    assert float(command[command.index("--encoder-lr") + 1]) == 2.123456789e-5
    assert float(command[command.index("--head-lr") + 1]) == first.head_lr
    command = stages.stage_command(second, settings)
    assert float(command[command.index("--encoder-lr") + 1]) == 1.234567891e-6


def test_finetune_laya_rejects_heldout_data_eval_and_out(tmp_path):
    from musdk.tools import finetune_laya

    ok = ["--data", str(tmp_path / "t.jsonl"), "--base", str(tmp_path / "base"),
          "--out", str(tmp_path / "out")]
    for flag, bad in (("--data", "heldout/t.jsonl"), ("--out", "Heldout/out")):
        argv = list(ok)
        argv[argv.index(flag) + 1] = str(tmp_path / bad)
        with pytest.raises(SystemExit):
            finetune_laya.main(argv)
    with pytest.raises(SystemExit):
        finetune_laya.main([*ok, "--eval-data", str(tmp_path / "HELDOUT" / "e.jsonl")])


def test_finetune_laya_missing_torch_prints_install_hint(tmp_path, monkeypatch, capsys):
    from musdk.tools import finetune_laya

    monkeypatch.setitem(sys.modules, "torch", None)
    code = finetune_laya.main(["--data", str(tmp_path / "t.jsonl"), "--base", str(tmp_path / "b"),
                               "--out", str(tmp_path / "out")])
    assert code == 1
    err = capsys.readouterr().err
    assert "torch is not installed" in err and "musdk-ai[train]" in err
