"""Bekko v0 decision models on a laptop CPU with ONNX Runtime: no PyTorch, about 100 MB of RAM for 17M.

Python port of browser/src/core.js and decision.js, with the query budget of
src/bekko_system_one/query_budget.py, from github.com/hotchpotch/bekko-system-one
(MIT License, Copyright (c) 2026 Yuichi Tateno).

The model directory is a release's onnx_browser/ folder: manifest.json, model.onnx and tokenizer.json
(hotchpotch/bekko-system-one-v0-17m: 29 MB, INT8 embeddings, FP32 blocks).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from musdk.runtime.decision import Backend, Decision, Kind, State

YES = "Yes, the condition in the question holds."
NO = "No, the condition in the question does not hold."
# Candidates share the prefix in one run; this caps candidates x length x (prefix + length) per run.
ATTENTION_PAIRS_PER_RUN = 1_048_576


def split_budget(instruction_len: int, state_len: int, budget: int) -> tuple[int, int]:
    """Half the budget each, unused room passed to the other field, the instruction favoured on odd budgets."""
    n_instruction = min(instruction_len, (budget + 1) // 2)
    n_state = min(state_len, budget // 2)
    n_instruction += min(instruction_len - n_instruction, budget - n_instruction - n_state)
    n_state += min(state_len - n_state, budget - n_instruction - n_state)
    return n_instruction, n_state


def render(state: State, options: list[str], kind: Kind) -> tuple[str, list[str]]:
    """The model's state text and candidate texts, in the format of the Bekko v0 training data."""
    if kind == "noul":
        noul_state = {"noul": {"yes": YES, "no": NO}, "state": state}
        return _compact_json(noul_state), [f"Candidate: false: {NO}", f"Candidate: true: {YES}"]
    return _compact_json(state), [f"Candidate: {i}: {option}" for i, option in enumerate(options)]


def softmax(logits: list[float]) -> list[float]:
    exps = np.exp(np.asarray(logits) - max(logits))
    return (exps / exps.sum()).tolist()


def _compact_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


class BekkoOnnx(Backend):
    max_options = 64

    def __init__(self, model_dir: Path, threads: int = 1, **kwargs):
        super().__init__(**kwargs)
        self.manifest = json.loads((model_dir / "manifest.json").read_text())
        self.name = f"bekko-onnx:{self.manifest['source_repository']}@{self.manifest['source_revision']}"
        self.tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        session_options = ort.SessionOptions()
        session_options.intra_op_num_threads = threads
        session_options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(model_dir / self.manifest["model_file"]), session_options,
                                            providers=["CPUExecutionProvider"])

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        state_text, candidates = render(state, options, kind)
        prefix = self._prefix_ids(question, state_text)
        doc_max = self.manifest["document_length"] - 1
        docs = [self._encode(text)[:doc_max] + [self.manifest["sep_token_id"]] for text in candidates]
        logits = self._logits(prefix, docs, self.manifest["tasks"].index(kind))
        return Decision(question, options, softmax(logits), kind, prompt_tokens=len(prefix))

    def _encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids

    def _prefix_ids(self, instruction: str, state_text: str) -> list[int]:
        instruction_marker, state_marker, separator = (self._encode(t) for t in ("Instruction: ", "State: ", "\n"))
        instruction_ids, state_ids = self._encode(instruction), self._encode(state_text)
        budget = self.manifest["query_length"] - 2 - len(instruction_marker) - len(state_marker) - len(separator)
        n_instruction, n_state = split_budget(len(instruction_ids), len(state_ids), budget)
        body = (instruction_marker + instruction_ids[:n_instruction] + separator
                + state_marker + state_ids[:n_state])
        return [self.manifest["cls_token_id"], *body, self.manifest["sep_token_id"]]

    def _logits(self, prefix: list[int], docs: list[list[int]], column: int) -> list[float]:
        doc_len = max(map(len, docs))
        batch_size = max(1, ATTENTION_PAIRS_PER_RUN // (doc_len * (len(prefix) + doc_len)))
        logits: list[float] = []
        prefix_ids, prefix_mask = self._padded([prefix])
        for offset in range(0, len(docs), batch_size):
            batch = docs[offset: offset + batch_size]
            doc_ids, doc_mask = self._padded(batch)
            feeds = {"prefix_ids": prefix_ids, "prefix_mask": prefix_mask, "doc_ids": doc_ids, "doc_mask": doc_mask,
                     "owners": np.zeros(len(batch), dtype=np.int64)}
            output = self.session.run(["logits"], feeds)[0]
            logits += output[:, column].astype(float).tolist()
        return logits

    def _padded(self, rows: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        width = max(map(len, rows))
        ids = np.full((len(rows), width), self.manifest["pad_token_id"], dtype=np.int64)
        mask = np.zeros((len(rows), width), dtype=bool)
        for i, row in enumerate(rows):
            ids[i, : len(row)] = row
            mask[i, : len(row)] = True
        return ids, mask
