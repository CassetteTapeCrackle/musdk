"""GLiNER2.5-Decide backend: the 340M English DeBERTa-v3-large classifier from fastino.

Inference uses gliner2 2.2.2's Classifier facade. The checkpoint has a 512-token context and
a default ClassificationConfig candidate cap of 64 labels per task. State dicts are sent as
compact JSON text.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable

from musdk.runtime.decision import Backend, Decision, Kind, State

MODEL_ID = "fastino/GLiNER2.5-Decide"
REVISION = "9d1bfb848cd16d93ee56ccbc59cd92bf0f284d90"
CONTEXT_TOKENS = 512

SchemaBuilder = Callable[[str, list[str], Kind], object]

# gliner2 rejects these characters in labels because they collide with its prompt markers.
_SAFE_LABELS = str.maketrans({"(": "<", ")": ">", "[": "{", "]": "}"})


def _label_map(options: list[str]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    used: set[str] = set()
    for option in options:
        base = option.translate(_SAFE_LABELS)
        label = base
        suffix = 2
        while label in used:
            label = f"{base} ~{suffix}"
            suffix += 1
        used.add(label)
        mapping[label] = option
    return mapping


def _load_classifier(model_id: str, revision: str | None, device: str | None) -> object:
    from gliner2.classification import Classifier

    options: dict[str, object] = {}
    if revision is not None:
        options["revision"] = revision
    if device is not None:
        options["device"] = device
    return Classifier.from_pretrained(model_id, **options)


def _build_schema(question: str, options: list[str], kind: Kind) -> object:
    from gliner2.classification import ClassificationSchema

    labels = list(options) if kind == "noul" else {option: option for option in options}
    return ClassificationSchema().single("q", labels, instruction=question)


def _state_text(state: State) -> str:
    if isinstance(state, str):
        return state
    return json.dumps(state, ensure_ascii=False, separators=(",", ":"))


def _probability(value: object, context: str) -> float:
    try:
        probability = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context}: probability is not a number: {value!r}") from exc
    if not math.isfinite(probability) or not 0.0 <= probability <= 1.0:
        raise ValueError(f"{context}: probability must be in [0, 1], got {value!r}")
    return probability


def _normalized(values: list[float], context: str) -> list[float]:
    total = sum(values)
    if not math.isfinite(total) or total <= 0:
        raise ValueError(f"{context}: probabilities need a positive finite sum, got {total!r}")
    return [value / total for value in values]


class GLiNER2Backend(Backend):
    max_options = 64

    def __init__(self, classifier: object | None = None,
                 schema_builder: SchemaBuilder | None = None, model_id: str = MODEL_ID,
                 revision: str | None = REVISION, device: str | None = None, **kwargs):
        super().__init__(**kwargs)
        self.classifier = (classifier if classifier is not None
                           else _load_classifier(model_id, revision, device))
        self.schema_builder = schema_builder or _build_schema
        self.name = f"gliner2:{model_id}" + (f"@{revision}" if revision else "")

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        labels = _label_map(options)
        schema = self.schema_builder(question, list(labels), kind)
        result = self.classifier.classify(_state_text(state), schema)
        probabilities = dict(result.probabilities("q"))
        if kind == "noul":
            if "yes" not in probabilities:
                raise ValueError(f"{self.name}: noul answer has no 'yes' probability")
            yes = _probability(probabilities["yes"], f"{self.name} noul")
            return Decision(question, options, [1.0 - yes, yes], kind)
        missing = [original for label, original in labels.items() if label not in probabilities]
        if missing:
            raise ValueError(f"{self.name}: answer is missing probabilities for {missing!r}")
        by_option = {original: probabilities[label] for label, original in labels.items()}
        values = [_probability(by_option[option], f"{self.name} option {option!r}")
                  for option in options]
        return Decision(question, options, _normalized(values, self.name), kind)
