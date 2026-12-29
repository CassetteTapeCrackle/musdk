"""Crivo-17M and Crivo-68M typed-decision models (tardellirs/crivo-17m, tardellirs/crivo-68m).

The models ship no PyPI package. The Hugging Face snapshot carries crivo.py and model.py, which import
torch, transformers and safetensors only when a real backend is constructed. The snapshot directory is
added to sys.path so crivo.py can import its sibling model.py. Probabilities are the model's raw
softmax scores, not calibrated.
"""

from __future__ import annotations

import sys
from pathlib import Path

from musdk.runtime.decision import Backend, Decision, Kind, State

CRIVO_REVISIONS = {
    "tardellirs/crivo-17m": "8e42a0dbc309ca3360bfa94ebfd30061d6994ba7",
    "tardellirs/crivo-68m": "9c93d5f78dbe2ff0aed00d82fcb7a4cc8c908a75",
}
QUESTION_KEY = "q"


def snapshot_dir(path_or_id: str | Path, revision: str | None = None) -> Path:
    """Use an existing local snapshot directory, or download the pinned Hugging Face snapshot."""
    path = Path(path_or_id)
    if path.is_dir():
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(str(path_or_id), revision=revision))


def load_crivo(path_or_id: str | Path, revision: str | None = None, device: str | None = None,
               max_length: int = 32768) -> object:
    snapshot = snapshot_dir(path_or_id, revision)
    sys.path.insert(0, str(snapshot))
    from crivo import Crivo
    return Crivo(snapshot, device=device, max_length=max_length)


class CrivoBackend(Backend):
    max_options = 64

    def __init__(self, model_path_or_id: str | Path = "tardellirs/crivo-17m",
                 revision: str | None = None, model: object | None = None, device: str | None = None,
                 max_length: int = 32768, **kwargs):
        super().__init__(**kwargs)
        revision = revision or CRIVO_REVISIONS.get(str(model_path_or_id))
        self.model_path_or_id = model_path_or_id
        self.revision = revision
        self.name = f"crivo:{model_path_or_id}@{revision}" if revision else f"crivo:{model_path_or_id}"
        self._model = model if model is not None else load_crivo(model_path_or_id, revision, device, max_length)

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        if kind == "noul":
            out = self._model.answer(state, {QUESTION_KEY: {"type": "noul", "instructions": question}})
            probs = self._noul_probs(out)
            return Decision(question, options, probs, kind)
        criteria = {option: option for option in options}
        if len(criteria) != len(options):
            raise ValueError(f"{self.name}: duplicate options cannot be mapped to choice criteria")
        out = self._model.answer(state, {QUESTION_KEY: {
            "type": "choice", "instructions": question, "criteria": criteria,
        }})
        probs = self._choice_probs(out, options)
        return Decision(question, options, probs, kind)

    def _result(self, out: object) -> dict:
        if not isinstance(out, dict) or not isinstance(out.get(QUESTION_KEY), dict):
            raise TypeError(f"{self.name}: model answer has no {QUESTION_KEY!r} result")
        return out[QUESTION_KEY]

    def _choice_probs(self, out: object, options: list[str]) -> list[float]:
        result = self._result(out)
        by_option = result.get("probabilities")
        if not isinstance(by_option, dict):
            raise TypeError(f"{self.name}: choice result has no probabilities")
        missing = [o for o in options if o not in by_option]
        if missing:
            raise ValueError(f"{self.name}: choice result is missing probabilities for {missing}")
        if len(by_option) != len(options):
            raise ValueError(f"{self.name}: expected {len(options)} choice probabilities, got {len(by_option)}")
        return [float(by_option[o]) for o in options]

    def _noul_probs(self, out: object) -> list[float]:
        result = self._result(out)
        if "noul" not in result:
            raise ValueError(f"{self.name}: noul result has no probability")
        p_yes = float(result["noul"])
        return [1.0 - p_yes, p_yes]
