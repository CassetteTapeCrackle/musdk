"""Tiny-Jev decision backend: a 0.6B Qwen3 model with a decision head, loaded through transformers.

Model repo: lostargon/Tiny-Jev at revision 62449fb3272d68fb8c8fe8a33082566643a76d0b.
Transformers and torch stay lazy imports so the core test suite runs without either package.
"""

from __future__ import annotations

from musdk.runtime.decision import Backend, Decision, Kind, State

MODEL_ID = "lostargon/Tiny-Jev"
REVISION = "62449fb3272d68fb8c8fe8a33082566643a76d0b"


def _aligned_probabilities(probabilities: object, options: list[str], backend_name: str) -> list[float]:
    if (
        not isinstance(probabilities, dict)
        or len(probabilities) != len(options)
        or set(probabilities) != set(options)
    ):
        raise ValueError(f"{backend_name}: model probabilities do not match the options")
    return [float(probabilities[option]) for option in options]


class TinyJev(Backend):
    name = f"tiny-jev:{MODEL_ID}@{REVISION}"

    def __init__(
        self,
        tokenizer: object | None = None,
        model: object | None = None,
        model_id: str = MODEL_ID,
        revision: str | None = REVISION,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_id = model_id
        self.revision = revision
        self.tokenizer = tokenizer
        self.model = model
        if tokenizer is None or model is None:
            self._load()

    def _load(self) -> None:
        from transformers import AutoModel, AutoTokenizer

        options = {"revision": self.revision} if self.revision else {}
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.model_id, trust_remote_code=True, **options
            )
        if self.model is None:
            self.model = AutoModel.from_pretrained(
                self.model_id, trust_remote_code=True, **options
            ).eval()

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        if kind == "noul":
            p_yes = float(self.model.noul(self.tokenizer, state, question))
            return Decision(question, options, [1.0 - p_yes, p_yes], kind)
        result = self.model.decide(
            self.tokenizer,
            state,
            [{"kind": "choice", "instructions": question, "criteria": list(options)}],
        )[0]
        probabilities = result.get("probabilities") if isinstance(result, dict) else None
        return Decision(
            question,
            options,
            _aligned_probabilities(probabilities, options, self.name),
            kind,
        )
