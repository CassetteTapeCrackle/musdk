"""Decision-2.0-Kai-0.6B backend: typed Choice and Noul answers from one system_one call.

Model repo: vllm-sr/Decision-2.0-Kai-0.6B at revision cc7f30cda9e7c7b28c5f71ef33f01e09385f1c4b.
Transformers and torch stay lazy imports so the core test suite runs without either package.
"""

from __future__ import annotations

from musdk.runtime.decision import Backend, Decision, Kind, State

MODEL_ID = "vllm-sr/Decision-2.0-Kai-0.6B"
REVISION = "cc7f30cda9e7c7b28c5f71ef33f01e09385f1c4b"


def _aligned_probabilities(probabilities: object, options: list[str], backend_name: str) -> list[float]:
    if (
        not isinstance(probabilities, dict)
        or len(probabilities) != len(options)
        or set(probabilities) != set(options)
    ):
        raise ValueError(f"{backend_name}: model probabilities do not match the options")
    return [float(probabilities[option]) for option in options]


def _answer_for(response: object, backend_name: str) -> tuple[dict, dict]:
    if not isinstance(response, dict):
        raise ValueError(f"{backend_name}: model response must be a dict")  # noqa: TRY004
    answers = response.get("answers")
    answer = answers.get("q") if isinstance(answers, dict) else None
    if not isinstance(answer, dict):
        raise ValueError(f"{backend_name}: model response has no answer for question 'q'")  # noqa: TRY004
    error = answer.get("error")
    if error:
        raise ValueError(f"{backend_name}: model could not answer the question: {error}")
    usage = response.get("usage")
    return answer, usage if isinstance(usage, dict) else {}


class DecisionKai(Backend):
    name = f"decision-kai:{MODEL_ID}@{REVISION}"
    max_options = 255

    def __init__(
        self,
        model: object | None = None,
        model_id: str = MODEL_ID,
        revision: str | None = REVISION,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_id = model_id
        self.revision = revision
        self.model = model
        if model is None:
            self._load()

    def _load(self) -> None:
        from transformers import AutoModel

        options = {"revision": self.revision} if self.revision else {}
        self.model = AutoModel.from_pretrained(
            self.model_id, trust_remote_code=True, **options
        ).eval()

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        if kind == "noul":
            question_spec: dict[str, object] = {"type": "noul", "instructions": question}
        else:
            question_spec = {
                "type": "choice",
                "instructions": question,
                "criteria": {option: None for option in options},
            }
        response = self.model.system_one(state=state, questions={"q": question_spec})
        answer, usage = _answer_for(response, self.name)
        prompt_tokens = int(usage.get("input_tokens", 0))
        if kind == "noul":
            if "noul" not in answer:
                raise ValueError(f"{self.name}: noul answer has no probability")
            p_yes = float(answer["noul"])
            probs = [1.0 - p_yes, p_yes]
        else:
            probs = _aligned_probabilities(answer.get("probabilities"), options, self.name)
        return Decision(question, options, probs, kind, prompt_tokens=prompt_tokens)
