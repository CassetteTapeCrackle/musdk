"""Crivo fine-tuning tool: rows, encoding, CLI and dry-run run without torch; training runs with it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

from musdk.tools import export_crivo_training
from musdk.tools import finetune_crivo as tool


class FakeTok:
    cls_token_id = 2
    sep_token_id = 3
    pad_token_id = 0
    opt_id = 4

    def encode(self, text):
        return [10 + (ord(ch) % 10) for ch in text] if text else []


def choice_row(request: str = "mark buy milk as done", target=(1.0, 0.0)) -> dict:
    return {"type": "choice", "state": {"request": request},
            "instructions": "Which tool?", "criteria": {"complete_task": "complete_task", "add_task": "add_task"},
            "target": list(target), "src": "app/todo"}


def noul_row(target=(0.0, 1.0)) -> dict:
    return {"type": "noul", "state": {"request": "x"}, "instructions": "Can it?",
            "criteria": {"false": "", "true": ""}, "target": list(target), "src": "app/todo"}


def write_rows(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


@pytest.fixture
def base_dir(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    for name in tool.REQUIRED_BASE_FILES:
        (base / name).write_bytes(b"")
    (base / "crivo.py").write_text("# crivo")
    (base / "config.json").write_text(json.dumps({
        "hidden_size": 8, "max_position_embeddings": 7999, "decision": {"opt_token": "[OPT]"}}))
    return base


def cli(tmp_path, base, *extra, data=None, eval_data=None):
    data = data or write_rows(tmp_path / "train.jsonl", [choice_row(), noul_row()])
    argv = ["--data", str(data), "--base", str(base), "--out", str(tmp_path / "out"), *extra]
    if eval_data:
        argv += ["--eval-data", str(eval_data)]
    return argv


# --- rows -----------------------------------------------------------------------------------

def test_option_texts_match_crivo_onnx():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    from musdk.backends import crivo_onnx

    cases = [("choice", {"add": "add", "delete": "remove it", "x": None}),
             ("noul", None), ("noul", {"false": "no way", "true": "yes way"})]
    for qtype, criteria in cases:
        assert tool.option_texts(qtype, criteria) == crivo_onnx.option_texts(qtype, criteria)


def test_encode_row_layout_matches_crivo_onnx_when_state_fits():
    pytest.importorskip("onnxruntime")
    pytest.importorskip("tokenizers")
    from musdk.backends import crivo_onnx

    tok = FakeTok()
    ids, positions, qtype, target = tool.encode_row(tok, choice_row(), max_length=512)
    expected = crivo_onnx.encode_question(
        tok, {"request": "mark buy milk as done"}, "Which tool?", ["complete_task", "add_task"], "choice")
    assert (ids, positions, qtype) == expected
    assert target == [1.0, 0.0]
    ids, positions, qtype, _ = tool.encode_row(tok, noul_row(), max_length=512)
    assert (ids, positions, qtype) == crivo_onnx.encode_question(tok, {"request": "x"}, "Can it?",
                                                                 ["no", "yes"], "noul")


def test_encode_row_cuts_only_the_state_and_keeps_every_option():
    tok = FakeTok()
    ids, positions, _, _ = tool.encode_row(tok, choice_row("x" * 500), max_length=100)
    assert len(ids) <= 100
    assert len(positions) == 2
    assert all(ids[p] == tok.opt_id for p in positions)
    assert ids[0] == tok.cls_token_id and ids.count(tok.sep_token_id) == 2


def test_encode_row_returns_none_when_options_leave_no_room_for_state():
    assert tool.encode_row(FakeTok(), choice_row(), max_length=40) is None
    items, skipped = tool.encode_rows(FakeTok(), [choice_row(), choice_row()], max_length=40)
    assert items == [] and skipped == 2


def test_rows_from_export_crivo_training_validate():
    example = {"kind": "choice", "options": ["a", "b"], "label": "b", "label_index": 1, "state": {"r": 1},
               "question": "Which?", "category": "todo", "request_id": "r1"}
    noul = {**example, "kind": "noul", "options": ["no", "yes"], "label": "yes", "label_index": 1}
    for item in (example, noul):
        row = tool.validate_row(export_crivo_training.to_crivo_row(item), "t")
        assert sum(row["target"]) == pytest.approx(1.0)


def test_validate_row_normalises_and_rejects_bad_targets():
    assert tool.validate_row(choice_row(target=(2, 2)), "t")["target"] == [0.5, 0.5]
    for target, message in (([1.0], "needs 2 values"), ([0.0, 0.0], "positive sum"),
                            ([-1.0, 2.0], "non-negative"), ([float("nan"), 1.0], "non-negative"),
                            ([True, 1.0], "non-negative")):
        with pytest.raises(ValueError, match=message):
            tool.validate_row(choice_row(target=target), "t")
    with pytest.raises(ValueError, match="missing 'criteria'"):
        tool.validate_row({k: v for k, v in choice_row().items() if k != "criteria"}, "t")
    with pytest.raises(ValueError, match="unsupported question type"):
        tool.validate_row({**choice_row(), "type": "score"}, "t")


def test_load_rows_names_file_and_line(tmp_path):
    good = write_rows(tmp_path / "ok.jsonl", [choice_row(), noul_row()])
    assert len(tool.load_rows(good)) == 2
    bad = tmp_path / "bad.jsonl"
    bad.write_text(json.dumps(choice_row()) + "\n\n{oops\n")
    with pytest.raises(ValueError, match=r"bad\.jsonl:3: invalid JSON"):
        tool.load_rows(bad)
    with pytest.raises(ValueError, match="not found"):
        tool.load_rows(tmp_path / "missing.jsonl")
    (tmp_path / "empty.jsonl").write_text("\n")
    with pytest.raises(ValueError, match="no rows"):
        tool.load_rows(tmp_path / "empty.jsonl")


def test_effective_max_length_is_capped_by_position_embeddings():
    assert tool.effective_max_length(20000, {"max_position_embeddings": 7999}) == 7999
    assert tool.effective_max_length(2048, {"max_position_embeddings": 7999}) == 2048
    assert tool.effective_max_length(2048, {}) == 2048


def test_learning_rate_warms_up_then_decays_to_zero():
    factors = [tool.learning_rate_factor(step, 100) for step in range(100)]
    assert factors[0] < factors[2] <= 1.0
    assert max(factors) == pytest.approx(1.0)
    assert factors[-1] < 0.05
    assert factors[10] > factors[50] > factors[90]


# --- command line ---------------------------------------------------------------------------

def test_dry_run_prints_plan_without_importing_torch(tmp_path, base_dir, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)  # an import would raise
    eval_data = write_rows(tmp_path / "val.jsonl", [choice_row()])
    code = tool.main(cli(tmp_path, base_dir, "--epochs", "2", "--batch-size", "1", "--grad-accum", "2",
                         "--lr", "3e-5", "--dry-run", eval_data=eval_data))
    assert code == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["dry_run"] is True
    assert plan["train_rows"] == 2 and plan["train_types"] == {"choice": 1, "noul": 1}
    assert plan["eval_rows"] == 1
    assert plan["optimizer_steps"] == 2  # 2 epochs x 2 micro-batches / accumulation 2
    assert plan["lr"] == 3e-5 and plan["head_lr"] == pytest.approx(1.5e-4)
    assert plan["max_length"] == 2048
    assert not (tmp_path / "out").exists()


def test_cli_defaults_match_the_pipeline_adapter_flags(tmp_path, base_dir):
    args = tool.parse_args(cli(tmp_path, base_dir))
    assert (args.epochs, args.batch_size, args.grad_accum, args.seed, args.device) == (3, 8, 1, 0, "auto")
    assert args.eval_data is None and args.gradient_checkpointing is True
    forwarded = tool.parse_args(cli(tmp_path, base_dir, "--device", "cpu", "--epochs", "1", "--batch-size", "4",
                                    "--lr", "0.0001", "--seed", "7", "--max-length", "512", "--dry-run"))
    assert forwarded.lr == 1e-4 and forwarded.seed == 7 and forwarded.max_length == 512


def test_heldout_paths_are_refused_on_every_option(tmp_path, base_dir):
    data = write_rows(tmp_path / "train.jsonl", [choice_row()])
    held = tmp_path / "HeldOut"
    held.mkdir()
    ok = {"--data": data, "--base": base_dir, "--out": tmp_path / "out"}
    for flag in ("--data", "--base", "--out", "--eval-data"):
        chosen = {**ok, flag: held / "x"}
        argv = [part for key, value in chosen.items() for part in (key, str(value))]
        with pytest.raises(SystemExit) as raised:
            tool.main([*argv, "--dry-run"])
        assert raised.value.code == 2


def test_library_functions_refuse_heldout_paths_directly(tmp_path, base_dir):
    from types import SimpleNamespace

    from musdk.tools import finetune_laya

    held = tmp_path / "heldout" / "x"
    with pytest.raises(ValueError, match="heldout"):
        export_crivo_training.load_examples(held)

    data = write_rows(tmp_path / "train.jsonl", [choice_row()])
    base_ns = {"data": data, "eval_data": None, "base": base_dir, "out": tmp_path / "out"}
    for field in ("data", "eval_data", "base", "out"):
        ns = SimpleNamespace(**{**base_ns, field: held})
        with pytest.raises(ValueError, match="heldout"):
            tool.run_finetune(ns, [choice_row()], None, {"hidden_size": 8})
        with pytest.raises(ValueError, match="heldout"):
            finetune_laya.run_finetune(ns)

    with pytest.raises(SystemExit) as raised:
        finetune_laya.main(["--data", str(data), "--base", str(held), "--out", str(tmp_path / "out")])
    assert raised.value.code == 2


def test_invalid_numbers_and_same_out_and_base_are_usage_errors(tmp_path, base_dir):
    for extra in (["--epochs", "0"], ["--batch-size", "0"], ["--grad-accum", "0"], ["--lr", "0"],
                  ["--max-length", "8"]):
        with pytest.raises(SystemExit):
            tool.parse_args(cli(tmp_path, base_dir, *extra))
    data = write_rows(tmp_path / "t.jsonl", [choice_row()])
    with pytest.raises(SystemExit):
        tool.parse_args(["--data", str(data), "--base", str(base_dir), "--out", str(base_dir)])


def test_base_directory_problems_are_reported(tmp_path, base_dir, capsys):
    (base_dir / "model.py").unlink()
    assert tool.main(cli(tmp_path, base_dir, "--dry-run")) == 1
    assert "missing model.py" in capsys.readouterr().err
    assert tool.main(cli(tmp_path, tmp_path / "nope", "--dry-run")) == 1
    assert "not found" in capsys.readouterr().err


def test_bad_rows_make_the_command_fail_with_the_line(tmp_path, base_dir, capsys):
    data = write_rows(tmp_path / "bad.jsonl", [choice_row(), choice_row(target=(1.0,))])
    assert tool.main(cli(tmp_path, base_dir, "--dry-run", data=data)) == 1
    assert "bad.jsonl:2" in capsys.readouterr().err


def test_missing_torch_prints_install_hint(tmp_path, base_dir, capsys, monkeypatch):
    monkeypatch.setitem(sys.modules, "torch", None)
    assert tool.main(cli(tmp_path, base_dir)) == 1
    err = capsys.readouterr().err
    assert "torch is not installed" in err and "musdk-ai[train]" in err


# --- training with a tiny model (needs torch) -----------------------------------------------

@pytest.fixture
def torch_stack():
    torch = pytest.importorskip("torch")
    return torch


def tiny_model(torch):
    class Tiny(torch.nn.Module):
        """Scores the token that follows each [OPT] marker, like DecisionModel scores its encoder output."""

        def __init__(self):
            super().__init__()
            self.encoder = torch.nn.Embedding(50, 8)
            self.scorer = torch.nn.Linear(8, 1)

        def forward(self, input_ids, attention_mask, opt_positions, opt_mask, qtype):
            hidden = self.encoder(input_ids)
            index = (opt_positions + 1).unsqueeze(-1).expand(-1, -1, hidden.size(-1))
            logits = self.scorer(hidden.gather(1, index)).squeeze(-1)
            return torch.where(opt_mask, logits, torch.full_like(logits, -1e4))

    torch.manual_seed(0)
    return Tiny()


def tiny_items():
    # The option that carries token 12 is always right, whichever position it takes.
    items = []
    for index in range(16):
        first, second = (11, 12) if index % 2 == 0 else (12, 11)
        goal = [0.0, 1.0] if index % 2 == 0 else [1.0, 0.0]
        items.append(([2, 20, 3, 21, 3, 4, first, 4, second], [5, 7], 1, goal))
    return items


def test_collate_pads_and_masks(torch_stack):
    torch = torch_stack
    items = [([2, 5, 3, 4, 9], [3], 1, [1.0]), ([2, 5, 3, 4, 9, 4, 8], [3, 5], 0, [0.25, 0.75])]
    batch = tool.collate(torch, items, pad_id=0, pad_multiple=4)
    assert batch["input_ids"].shape == (2, 8)
    assert batch["attention_mask"].sum(1).tolist() == [5, 7]
    assert batch["opt_mask"].tolist() == [[True, False], [True, True]]
    assert batch["qtype"].tolist() == [1, 0]
    assert batch["target"][1].tolist() == [0.25, 0.75]


def test_soft_cross_entropy_ignores_masked_options(torch_stack):
    torch = torch_stack
    logits = torch.tensor([[0.0, 0.0, -1e4]])
    target = torch.tensor([[0.0, 1.0, 0.0]])
    mask = torch.tensor([[True, True, False]])
    assert float(tool.soft_cross_entropy(torch, logits, target, mask)) == pytest.approx(0.6931, abs=1e-3)


def test_fit_lowers_the_loss_and_scores_the_eval_items(torch_stack):
    torch = torch_stack
    model = tiny_model(torch)
    lines: list[str] = []
    summary = tool.fit(torch, model, tiny_items(), tiny_items()[:4], pad_id=0, device="cpu", epochs=6,
                       batch_size=4, grad_accum=2, lr=0.05, seed=0, log_every=1, log=lines.append)
    assert summary["steps"] == 12  # 6 epochs x 4 micro-batches / accumulation 2
    assert summary["epoch_loss"][-1] < summary["epoch_loss"][0]
    assert summary["eval"][-1]["accuracy"] == 1.0
    assert any(line.startswith("step ") for line in lines)


def test_fit_is_deterministic_for_a_seed(torch_stack):
    torch = torch_stack
    runs = []
    for _ in range(2):
        model = tiny_model(torch)
        runs.append(tool.fit(torch, model, tiny_items(), None, pad_id=0, device="cpu", epochs=2,
                             batch_size=3, grad_accum=1, lr=0.01, seed=5, log=lambda line: None)["epoch_loss"])
    assert runs[0] == runs[1]


def test_save_checkpoint_writes_weights_and_copies_the_base_files(torch_stack, base_dir, tmp_path):
    torch = torch_stack
    safetensors_torch = pytest.importorskip("safetensors.torch")
    model = tiny_model(torch)
    out = tmp_path / "ckpt"
    tool.save_checkpoint(torch, safetensors_torch.save_file, model, base_dir, out)
    saved = safetensors_torch.load_file(str(out / "model.safetensors"))
    assert set(saved) == set(model.state_dict())
    for name in tool.COPIED_FILES:
        assert (out / name).is_file()
