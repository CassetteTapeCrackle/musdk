"""Laya decision backend: the 421M English ModernBERT decision model from convaiinnovations/laya.

Inference uses laya 0.7.x on the classic encoder path (vegaml=False). Laya rounds choice
probabilities to four decimals, so the adapter renormalises them to sum to one.
"""

from __future__ import annotations

import math
import os

from musdk.runtime.decision import Backend, Decision, Kind, State

MODEL_ID = "convaiinnovations/laya"
REVISION = "ed6524f5ce8961e6b8dbd25004fa9b8ac8e80ec5"
# Classic encoder context is 512 tokens, with a 192-token head budget shared by the options.
CONTEXT_TOKENS = 512


def _load_agent(model_id: str, revision: str | None, device: str | None) -> object:
    os.environ.setdefault("USE_TF", "0")
    import laya

    return laya.load(model_id, device=device, revision=revision, vegaml=False)


def _probability(value: object, context: str) -> float:
    try:
        probability = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: probability is not a number: {value!r}") from exc
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"{context}: probability must be in [0, 1], got {value!r}")
    return probability


# Laya rounds to four decimals, so a true probability below 0.00005 arrives as 0.0. Flooring at
# half the rounding step keeps every probability positive for temperature calibration.
_MIN_PROBABILITY = 0.00005


def _normalized(values: list[float], context: str) -> list[float]:
    total = sum(values)
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"{context}: probabilities need a positive finite sum, got {total!r}")
    floored = [max(value, _MIN_PROBABILITY) for value in values]
    total = sum(floored)
    return [value / total for value in floored]


class LayaBackend(Backend):
    # Laya's 192-token head budget is shared by its options; 64 matches Backend's cap.
    max_options = 64

    def __init__(self, agent: object | None = None, model_id: str = MODEL_ID,
                 revision: str | None = REVISION, device: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self.agent = agent if agent is not None else _load_agent(model_id, revision, device)
        self.name = f"laya:{model_id}" + (f"@{revision}" if revision else "")

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        if kind == "noul":
            questions = {"q": {"type": "noul", "instructions": question}}
        else:
            questions = {"q": {"type": "choice", "instructions": question,
                               "criteria": {option: None for option in options}}}
        result = self.agent.predict(state, questions)
        answer = result["answers"]["q"]
        prompt_tokens = int((result.get("usage") or {}).get("input_tokens", 0))
        if kind == "noul":
            if "noul" not in answer:
                raise ValueError(f"{self.name}: noul answer has no 'noul' probability")
            yes = _probability(answer["noul"], f"{self.name} noul")
            return Decision(question, options, _normalized([1.0 - yes, yes], f"{self.name} noul"),
                            kind, prompt_tokens=prompt_tokens)
        probabilities = answer["probabilities"]
        missing = [option for option in options if option not in probabilities]
        if missing:
            raise ValueError(f"{self.name}: answer is missing probabilities for {missing!r}")
        values = [_probability(probabilities[option], f"{self.name} option {option!r}")
                  for option in options]
        return Decision(question, options, _normalized(values, self.name), kind,
                        prompt_tokens=prompt_tokens)
