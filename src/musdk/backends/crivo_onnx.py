"""Crivo ONNX Runtime backend: fine-tuned Crivo checkpoints through the same lean ONNX engine.

No torch or transformers import at runtime. Prompt encoding mirrors tardellirs/crivo-68m's
model.py (compact sorted JSON state, [CLS] instructions [SEP] state [SEP] [OPT] option ...).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from musdk.runtime.decision import Backend, Decision, Kind, State

QUESTION_TYPES = {"noul": 0, "choice": 1, "score": 2}
NOUL_FALSE = "No."
NOUL_TRUE = "Yes."
MAX_LENGTH = 32768
# Extreme logits underflow to exactly 0.0, which temperature calibration cannot take the log of.
MIN_PROBABILITY = 1e-6


class _Tok:
    def __init__(self, tokenizer_path: Path, opt_token: str, fallback_opt_id: int):
        self._tok = Tokenizer.from_file(str(tokenizer_path))
        self._tok.no_truncation()
        self.cls_token_id = self._tok.token_to_id("[CLS]")
        self.sep_token_id = self._tok.token_to_id("[SEP]")
        self.pad_token_id = self._tok.token_to_id("[PAD]")
        self.opt_id = self._tok.token_to_id(opt_token)
        if self.opt_id is None:
            self.opt_id = int(fallback_opt_id)

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        return self._tok.encode(text, add_special_tokens=False).ids


def render(content: object) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    return json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def option_texts(qtype: str, criteria: object) -> list[str]:
    if qtype == "choice":
        if not isinstance(criteria, dict):
            raise TypeError("choice criteria must be a mapping")
        texts = []
        for key, value in criteria.items():
            detail = render(value)
            texts.append(f"{key}: {detail}" if detail and detail != key else str(key))
        return texts
    if qtype == "noul":
        crit = criteria if isinstance(criteria, dict) else {}
        false = render(crit.get("false"))
        true = render(crit.get("true"))
        return [f"false: {false}" if false else NOUL_FALSE,
                f"true: {true}" if true else NOUL_TRUE]
    raise ValueError(f"unknown question type {qtype!r}")


def floor_probabilities(probs: list[float]) -> list[float]:
    """Lift every probability to MIN_PROBABILITY and renormalise to sum to one."""
    floored = [max(p, MIN_PROBABILITY) for p in probs]
    total = sum(floored)
    return [p / total for p in floored]


def encode_question(tok: _Tok, state: object, question: str, options: list[str],
                    kind: Kind, max_length: int = MAX_LENGTH) -> tuple[list[int], list[int], int]:
    qtype = "noul" if kind == "noul" else "choice"
    if kind == "noul":
        texts = option_texts("noul", None)
    else:
        texts = option_texts("choice", {option: option for option in options})
    state_ids = tok.encode(render(state))
    ids = [tok.cls_token_id, *tok.encode(render(question)), tok.sep_token_id, *state_ids, tok.sep_token_id]
    positions = []
    for text in texts:
        positions.append(len(ids))
        ids += [tok.opt_id, *tok.encode(text)]
    if len(ids) > max_length:
        raise ValueError(f"question needs {len(ids)} tokens, above the model limit of {max_length}"
                         " tokens (max_length or the config max_position_embeddings): shorten the"
                         " state or ask about fewer options")
    return ids, positions, QUESTION_TYPES[qtype]


class CrivoOnnxBackend(Backend):
    max_options = 64
    max_length = MAX_LENGTH

    def __init__(self, model_dir: Path | str, onnx_path: Path | str | None = None, *,
                 memory_pattern: bool = False, threads: int | None = None,
                 max_length: int = MAX_LENGTH, **kwargs):
        super().__init__(**kwargs)
        self.model_dir = Path(model_dir)
        self.onnx_path = Path(onnx_path) if onnx_path is not None else self.model_dir / "model.onnx"
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")
        with (self.model_dir / "config.json").open(encoding="utf-8") as file:
            self.cfg = json.load(file)
        # The encoder has no position table past max_position_embeddings: longer inputs fail or crawl.
        positions = self.cfg.get("max_position_embeddings")
        self.max_length = min(max_length, int(positions)) if positions else max_length
        decision = self.cfg.get("decision") or {}
        opt_token = decision.get("opt_token", "[OPT]")
        fallback_opt_id = decision.get("opt_token_id", -1)
        tokenizer_path = self.model_dir / "tokenizer.json"
        self.tok = _Tok(tokenizer_path, opt_token, fallback_opt_id)
        options = ort.SessionOptions()
        options.enable_mem_pattern = memory_pattern
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads is not None:
            options.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(self.onnx_path), sess_options=options,
                                            providers=["CPUExecutionProvider"])
        self.name = f"crivo-onnx:{self.onnx_path}"

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        ids, positions, qtype = encode_question(self.tok, state, question, options, kind,
                                                 self.max_length)
        k = len(positions)
        input_ids = np.array([ids], dtype=np.int64)
        marker_pos = np.array([positions], dtype=np.int64)
        feeds = {
            "input_ids": input_ids,
            "attention_mask": np.ones_like(input_ids),
            "opt_positions": marker_pos,
            "opt_mask": np.ones((1, k), dtype=bool),
            "qtype": np.array([qtype], dtype=np.int64),
        }
        logits = self.session.run(["logits"], feeds)[0][0, :k].astype(np.float64)
        if not np.isfinite(logits).all():
            raise ValueError(f"{self.name}: model returned non-finite logits")
        z = logits - logits.max()
        p = np.exp(z)
        p = p / p.sum()
        if kind == "noul":
            yes = float(p[1])
            probs = floor_probabilities([1.0 - yes, yes])
        else:
            probs = floor_probabilities([float(v) for v in p])
        return Decision(question, options, probs, kind, prompt_tokens=len(ids))
