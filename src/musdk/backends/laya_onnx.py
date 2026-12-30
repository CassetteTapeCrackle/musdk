"""Laya ONNX Runtime backend: weight-only int8 Laya without torch or transformers at runtime.

The model directory holds the Laya configuration and tokenizer, an ONNX graph (`model.onnx`), and
its external weight file (`model.onnx.data`) when present. The ONNX export and weight-only
MatMulNBits quantization follow github.com/gqgs/laya-onnx (Apache-2.0); the prompt layout and
temperature decoding mirror laya 0.7.x.
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from musdk.backends.laya import _normalized
from musdk.runtime.decision import Backend, Decision, Kind, State

QTYPES = {"choice": 0, "score": 1, "noul": 2}


def temp_bucket(qtype: int, k: int) -> str:
    """Temperature lookup bucket for a question type and option count."""
    if k <= 2:
        size = "2"
    elif k <= 5:
        size = "3-5"
    elif k <= 10:
        size = "6-10"
    else:
        size = "11+"
    return f"{qtype}:{size}"


class _Tok:
    """Small tokenizer adapter matching the interface build_sequence expects."""

    def __init__(self, tokenizer_dir: Path):
        self._tok = Tokenizer.from_file(str(tokenizer_dir / "tokenizer.json"))
        # Laya's tokenizer.json ships truncation at 48 tokens for prompt use; the decision prompt
        # needs the full context budget, so disable it and truncate explicitly in build_sequence.
        self._tok.no_truncation()
        self.mask_token = "[MASK]"
        self.mask_token_id = self._tok.token_to_id("[MASK]")
        self.cls_token_id = self._tok.token_to_id("[CLS]")
        self.sep_token_id = self._tok.token_to_id("[SEP]")
        self.pad_token_id = self._tok.token_to_id("[PAD]")

    def __call__(self, text: str, add_special_tokens: bool = False) -> dict[str, list[int]]:
        return {"input_ids": self._tok.encode(text, add_special_tokens=add_special_tokens).ids}


def render_options(q: dict[str, object]) -> list[str]:
    """Option texts in label order, matching Laya's question rendering."""
    t, crit = q["t"], q.get("crit")
    if t == "choice":
        return [k if not v else f"{k}: {v}" for k, v in crit.items()]
    if t == "score":
        return [f"level {i}: {c}" for i, c in enumerate(crit)]
    crit = crit or {}
    return ["false: " + (crit.get("false") or "no, the statement does not hold"),
            "true: " + (crit.get("true") or "yes, the statement holds")]


QUESTION_RESERVE = 48  # head tokens kept for the question text before options are shrunk
PROTECTED_STATE_KEYS = ("app", "request", "done_so_far")


def _shrink_options(opt_ids: list[list[int]], budget: int) -> list[list[int]]:
    """Cut the longest options first so the total fits budget, keeping each option marker."""
    floor = len(opt_ids)  # one marker token per option
    budget = max(budget, floor)
    low, high = 1, max(len(o) for o in opt_ids)
    while low < high:  # largest per-option cap whose total still fits the budget
        mid = (low + high + 1) // 2
        if sum(min(len(o), mid) for o in opt_ids) <= budget:
            low = mid
        else:
            high = mid - 1
    return [o[:low] for o in opt_ids]


def _state_ids(tok: _Tok, state: object, room: int) -> list[int]:
    """State tokens within room tokens; a dict with done_so_far keeps app, request and done_so_far."""
    mask_tok = tok.mask_token
    text = json.dumps(state, ensure_ascii=False).replace(mask_tok, " ")
    ids = tok(text, add_special_tokens=False)["input_ids"]
    if len(ids) <= room:
        return ids
    kept = ids[:room]
    if isinstance(state, dict) and "done_so_far" in state:
        keys = list(state)
        pieces = []
        for index, key in enumerate(keys):
            body = f"{json.dumps(key, ensure_ascii=False)}: {json.dumps(state[key], ensure_ascii=False)}"
            lead = "{" if index == 0 else ", "
            tail = "}" if index == len(keys) - 1 else ""
            piece = (lead + body + tail).replace(mask_tok, " ")
            pieces.append(tok(piece, add_special_tokens=False)["input_ids"])
        protected = [key in PROTECTED_STATE_KEYS for key in keys]
        left = max(0, room - sum(len(p) for p, keep in zip(pieces, protected, strict=True) if keep))
        kept = []
        for piece, keep in zip(pieces, protected, strict=True):
            take = len(piece) if keep else min(len(piece), left)
            left -= 0 if keep else take
            kept.extend(piece[:take])
        kept = kept[:room]
    warnings.warn(
        f"laya state truncated from {len(ids)} to {len(kept)} tokens to fit the context budget;"
        " the model sees only part of the state", stacklevel=3)
    return kept


def build_sequence(tok: _Tok, state: object, q: dict[str, object],
                   max_len: int, head_max_len: int) -> tuple[list[int], list[int]]:
    """Build the Laya prompt and return token ids plus option marker positions.

    The question keeps at least QUESTION_RESERVE head tokens: long option lists shrink their own
    text first. A state dict that carries done_so_far keeps app, request and done_so_far whole and
    truncates only the rest (app_state). Any truncation emits a UserWarning.
    """
    mask_tok = tok.mask_token
    opts = render_options(q)
    ins = str(q["ins"]).replace(mask_tok, " ")
    head_ids = tok(f"{q['t']} question: {ins}", add_special_tokens=False)["input_ids"]
    opt_ids = []
    for option in opts:
        text = " " + option.replace(mask_tok, " ")
        opt_ids.append([tok.mask_token_id] + tok(text, add_special_tokens=False)["input_ids"][:48])
    reserve = min(len(head_ids), QUESTION_RESERVE)
    if sum(len(o) for o in opt_ids) > head_max_len - reserve:
        shrunk = _shrink_options(opt_ids, head_max_len - reserve)
        warnings.warn(
            f"laya option texts shrunk to fit the {head_max_len}-token head budget "
            f"({len(opt_ids)} options); distinct options may look alike", stacklevel=2)
        opt_ids = shrunk
    head_budget = max(8, head_max_len - sum(len(o) for o in opt_ids))
    if len(head_ids) > head_budget:
        warnings.warn(f"laya question text truncated from {len(head_ids)} to {head_budget} tokens",
                      stacklevel=2)
    head_ids = head_ids[:head_budget]
    ids = [tok.cls_token_id] + head_ids + [tok.sep_token_id]
    markers = []
    for o in opt_ids:
        markers.append(len(ids))
        ids.extend(o)
    ids.append(tok.sep_token_id)
    room = max(0, max_len - len(ids) - 1)
    ids = ids + _state_ids(tok, state, room) + [tok.sep_token_id]
    return ids[:max_len], [m for m in markers if m < max_len]


class LayaOnnxBackend(Backend):
    """Laya decision backend backed by an exported ONNX model and ONNX Runtime."""

    max_options = 64

    def __init__(self, model_dir: Path | str, onnx_path: Path | str | None = None, *,
                 memory_pattern: bool = False, threads: int | None = None, **kwargs):
        super().__init__(**kwargs)
        self.model_dir = Path(model_dir)
        self.onnx_path = Path(onnx_path) if onnx_path is not None else self.model_dir / "model.onnx"
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        with (self.model_dir / "rl_agent_config.json").open(encoding="utf-8") as file:
            self.cfg = json.load(file)
        self.max_len = int(self.cfg.get("max_len", 512))
        self.head_max_len = int(self.cfg.get("head_max_len", 192))
        self.temperature = [float(t) for t in self.cfg.get("temperature", [1.0, 1.0, 1.0])]
        if len(self.temperature) != 3:
            raise ValueError(f"{self.onnx_path}: temperature must have 3 entries")
        self.temperature_by_options = dict(self.cfg.get("temperature_by_options") or {})
        self.tok = _Tok(self.model_dir / "tokenizer")
        options = ort.SessionOptions()
        # Disabling the memory pattern keeps peak RSS around 700 MB on CPU with the int8 model.
        options.enable_mem_pattern = memory_pattern
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads is not None:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.name = f"laya-onnx:{self.onnx_path}"

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        if kind == "noul":
            q = {"t": "noul", "ins": question, "crit": None}
        else:
            q = {"t": "choice", "ins": question, "crit": {option: None for option in options}}
        ids, markers = build_sequence(self.tok, state, q, self.max_len, self.head_max_len)
        k = len(markers)
        if k == 0:
            raise ValueError(f"{self.name}: no option markers survived the context budget")
        kcols = max(k, 2)
        input_ids = np.array([ids], dtype=np.int64)
        marker_pos = np.zeros((1, kcols), dtype=np.int64)
        marker_pos[0, :k] = markers
        marker_mask = np.zeros((1, kcols), dtype=bool)
        marker_mask[0, :k] = True
        qtype = QTYPES[q["t"]]
        feeds = {
            "input_ids": input_ids,
            "attention_mask": np.ones_like(input_ids),
            "marker_pos": marker_pos,
            "marker_mask": marker_mask,
            "qtype": np.array([qtype], dtype=np.int64),
        }
        logits = self.session.run(["logits", "act_logits"], feeds)[0][0, :k].astype(np.float64)
        if not np.isfinite(logits).all():
            raise ValueError(f"{self.name}: model returned non-finite logits")
        scale = self.temperature_by_options.get(temp_bucket(qtype, k), self.temperature[qtype])
        z = logits / scale
        z = z - z.max()
        p = np.exp(z)
        p = p / p.sum()
        if kind == "noul":
            yes = round(float(p[1]), 4)
            probs = _normalized([1.0 - yes, yes], f"{self.name} noul")
        else:
            rounded = [round(float(v), 4) for v in p]
            probs = _normalized(rounded, self.name)
        if len(probs) != len(options):
            raise ValueError(f"{self.name}: expected {len(options)} option probabilities")
        return Decision(question, options, probs, kind, prompt_tokens=len(ids))
