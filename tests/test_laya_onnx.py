import json
import math
import subprocess
import sys
import types
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("onnxruntime")
pytest.importorskip("tokenizers")

from musdk.backends.laya_onnx import LayaOnnxBackend, build_sequence, render_options
from musdk.backends.registry import BACKEND_NAMES, build_backend
from musdk.tools import build_crivo_onnx, build_laya_onnx


class FakeTok:
    mask_token = "[MASK]"
    mask_token_id = 1
    cls_token_id = 2
    sep_token_id = 3

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [10 + (ord(ch) % 20) for ch in text]}


class FakeSession:
    def __init__(self, logits):
        self.logits = logits
        self.feeds = []

    def run(self, outputs, feeds):
        self.feeds.append(feeds)
        k = len(feeds["marker_pos"][0])
        return [np.array([self.logits[:k]], dtype=np.float32), np.zeros((1, 2), dtype=np.float32)]


def backend_with_fake(logits: list[float]) -> tuple[LayaOnnxBackend, FakeSession]:
    backend = object.__new__(LayaOnnxBackend)
    backend.name = "laya-onnx:test"
    backend.tok = FakeTok()
    backend.session = FakeSession(logits)
    backend.max_len = 512
    backend.head_max_len = 192
    backend.temperature = [1.0, 1.0, 1.0]
    backend.temperature_by_options = {}
    return backend, backend.session


def test_render_options_choice_and_noul():
    assert render_options({"t": "choice", "crit": {"a": None, "b": "second"}}) == ["a", "b: second"]
    assert render_options({"t": "noul", "crit": None}) == [
        "false: no, the statement does not hold",
        "true: yes, the statement holds",
    ]


def test_build_sequence_marks_options_and_truncates_state():
    tok = FakeTok()
    q = {"t": "choice", "ins": "Pick one", "crit": {"alpha": None, "beta": None}}
    with pytest.warns(UserWarning, match="state truncated"):
        ids, markers = build_sequence(tok, {"request": "x" * 300}, q, max_len=90, head_max_len=64)
    assert ids[0] == tok.cls_token_id
    assert ids[-1] == tok.sep_token_id
    assert len(ids) <= 90
    assert len(markers) == 2 and markers == sorted(markers)
    assert all(ids[position] == tok.mask_token_id for position in markers)
    longer, longer_markers = build_sequence(tok, {"request": "x" * 300}, q, max_len=512, head_max_len=64)
    assert len(longer) > len(ids)
    assert longer_markers == markers


def test_choice_decoding_matches_laya_rounding_and_normalization():
    backend, session = backend_with_fake([0.0, 0.0, 0.0])
    decision = backend._choice({"request": "x"}, "Which?", ["a", "b", "c"], "choice")
    assert decision.probs == pytest.approx([1 / 3] * 3)
    feeds = session.feeds[0]
    assert feeds["marker_mask"].tolist() == [[True, True, True]]
    assert feeds["qtype"].tolist() == [0]


def test_noul_decoding_returns_yes_probability():
    backend, session = backend_with_fake([0.0, math.log(3.0)])
    decision = backend._choice({"request": "x"}, "Can it?", ["no", "yes"], "noul")
    assert decision.probs == pytest.approx([0.25, 0.75])
    assert session.feeds[0]["qtype"].tolist() == [2]


def test_registry_advertises_laya_onnx_and_requires_path():
    assert "laya-onnx" in BACKEND_NAMES
    with pytest.raises(ValueError, match="requires a path"):
        build_backend("laya-onnx")


def test_done_so_far_survives_state_truncation_with_a_warning():
    tok = FakeTok()
    q = {"t": "choice", "ins": "Pick one", "crit": {"alpha": None, "beta": None}}
    state = {"app": "todo", "request": "finish it",
             "app_state": {"tasks": [f"task number {i}" for i in range(80)]},
             "done_so_far": ["step one", "step two"]}
    with pytest.warns(UserWarning, match="state truncated"):
        ids, _ = build_sequence(tok, state, q, max_len=300, head_max_len=64)
    assert len(ids) <= 300
    done = tok('"done_so_far": ["step one", "step two"]}')["input_ids"]
    assert ids[-1 - len(done):-1] == done
    request = tok('"request": "finish it"')["input_ids"]
    assert any(ids[i:i + len(request)] == request for i in range(len(ids)))


def test_state_that_fits_is_not_changed_and_does_not_warn(recwarn):
    tok = FakeTok()
    q = {"t": "choice", "ins": "Pick one", "crit": {"alpha": None, "beta": None}}
    state = {"app": "todo", "request": "x", "app_state": {}, "done_so_far": []}
    ids, _ = build_sequence(tok, state, q, max_len=512, head_max_len=192)
    expected = tok(json.dumps(state))["input_ids"]
    assert ids[-1 - len(expected):-1] == expected
    assert not [w for w in recwarn if "laya" in str(w.message)]


def test_plain_state_truncation_warns():
    tok = FakeTok()
    q = {"t": "choice", "ins": "Pick one", "crit": {"alpha": None, "beta": None}}
    with pytest.warns(UserWarning, match="state truncated"):
        build_sequence(tok, {"request": "x" * 600}, q, max_len=200, head_max_len=64)


def test_many_options_keep_the_question_text_and_warn():
    tok = FakeTok()
    ins = "Which task for tool complete_task arg id?"
    q = {"t": "choice", "ins": ins, "crit": {f"task number {i}: some detail": None for i in range(61)}}
    with pytest.warns(UserWarning, match="option texts shrunk"):
        ids, markers = build_sequence(tok, {"request": "x"}, q, max_len=512, head_max_len=192)
    assert len(markers) == 61
    question = tok(f"choice question: {ins}")["input_ids"]
    assert ids[1:1 + len(question)] == question
    assert markers[0] == 1 + len(question) + 1


# build_laya_onnx and build_crivo_onnx: import hygiene, checkpoint checks, clean rebuilds.

def fake_onnx_module():
    def save_model(model, path, location="model.onnx.data", **kwargs):
        target = Path(path)
        with (target.parent / location).open("ab") as data:  # the real call appends like this
            data.write(model)
        target.write_bytes(b"graph")

    return types.SimpleNamespace(save_model=save_model)


@pytest.mark.parametrize("module", ["build_laya_onnx", "build_crivo_onnx"])
def test_build_tool_help_works_without_the_onnx_extra(module):
    code = ("import sys; sys.modules['onnx'] = None; sys.modules['torch'] = None; "
            f"from musdk.tools.{module} import main; main(['--help'])")
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr
    assert "--checkpoint" in result.stdout


def test_laya_checkpoint_check_names_every_missing_part(tmp_path):
    (tmp_path / "rl_agent_config.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match=r"model\.safetensors, encoder, tokenizer"):
        build_laya_onnx.check_checkpoint(tmp_path)
    (tmp_path / "model.safetensors").write_bytes(b"")
    (tmp_path / "encoder").mkdir()
    (tmp_path / "tokenizer").mkdir()
    build_laya_onnx.check_checkpoint(tmp_path)


def test_laya_main_reports_missing_checkpoint_files(tmp_path, capsys):
    assert build_laya_onnx.main(["--checkpoint", str(tmp_path), "--out", str(tmp_path / "out")]) == 1
    assert "missing" in capsys.readouterr().err


def test_save_artifact_rebuild_replaces_data_file_and_keeps_unrelated_files(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "onnx", fake_onnx_module())
    out = tmp_path / "artifact"
    build_laya_onnx.save_artifact(b"first-weights", out)
    (out / "notes.txt").write_text("keep")
    build_laya_onnx.save_artifact(b"second", out)
    assert (out / "model.onnx.data").read_bytes() == b"second"
    assert (out / "notes.txt").read_text() == "keep"
    assert sorted(path.name for path in out.iterdir()) == ["model.onnx", "model.onnx.data", "notes.txt"]


def test_link_or_copy_falls_back_to_copy_when_symlinks_fail(tmp_path, monkeypatch):
    source = tmp_path / "weights.safetensors"
    source.write_bytes(b"w")

    def refuse(self, target, *args, **kwargs):
        raise OSError("symlinks not permitted")

    monkeypatch.setattr(Path, "symlink_to", refuse)
    build_laya_onnx.link_or_copy(source, tmp_path / "copy.safetensors")
    assert (tmp_path / "copy.safetensors").read_bytes() == b"w"
    assert not (tmp_path / "copy.safetensors").is_symlink()


def test_crivo_checkpoint_check_and_block_size_validation(tmp_path, capsys):
    with pytest.raises(FileNotFoundError, match=r"model\.safetensors.*model\.py"):
        build_crivo_onnx.check_checkpoint(tmp_path)
    with pytest.raises(ValueError, match="block_size must be positive"):
        build_crivo_onnx.build(tmp_path, tmp_path / "out", block_size=0)
    with pytest.raises(SystemExit):
        build_crivo_onnx.main(["--checkpoint", str(tmp_path), "--out", str(tmp_path / "o"),
                               "--block-size", "0"])
    assert "--block-size must be positive" in capsys.readouterr().err


def test_crivo_block_size_defaults_agree():
    import inspect

    assert build_crivo_onnx.DEFAULT_BLOCK_SIZE == 32
    for function in (build_crivo_onnx.build, build_crivo_onnx.quantize_weights):
        assert inspect.signature(function).parameters["block_size"].default == 32
