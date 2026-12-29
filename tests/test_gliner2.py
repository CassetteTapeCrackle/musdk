import importlib.util
import os
from pathlib import Path

import pytest

from musdk.backends.gliner2 import MODEL_ID, REVISION, GLiNER2Backend

STATE = {"request": "delete the rent task"}
OPTIONS = ["add a task", "delete a task", "rename a task"]


class FakeResult:
    def __init__(self, probabilities):
        self._probabilities = probabilities

    def probabilities(self, task):
        assert task == "q"
        return self._probabilities


class FakeClassifier:
    def __init__(self, probabilities=None):
        self.probabilities = probabilities or {}
        self.calls = []

    def classify(self, text, schema):
        self.calls.append((text, schema))
        return FakeResult(self.probabilities)


def fake_schema_builder(question, options, kind):
    return {"task": "q", "question": question, "labels": tuple(options), "kind": kind}


def _weights_cached() -> bool:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    return (cache / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots" / REVISION).is_dir()


def test_choice_sends_compact_state_json_and_normalizes_probabilities():
    fake = FakeClassifier({"rename a task": 0.1998, "add a task": 0.1, "delete a task": 0.7})
    backend = GLiNER2Backend(classifier=fake, schema_builder=fake_schema_builder)
    decision = backend.choice(STATE, "Which tool?", OPTIONS)

    text, schema = fake.calls[0]
    assert text == '{"request":"delete the rent task"}'
    assert schema == {"task": "q", "question": "Which tool?",
                      "labels": tuple(OPTIONS), "kind": "choice"}
    assert decision.options == OPTIONS
    assert decision.probs == pytest.approx(
        [0.1 / 0.9998, 0.7 / 0.9998, 0.1998 / 0.9998]
    )
    assert sum(decision.probs) == pytest.approx(1.0)


def test_choice_replaces_label_characters_the_package_rejects_and_maps_back():
    options = ["friday (Friday 2027-01-01)", "add a task"]
    fake = FakeClassifier({"friday <Friday 2027-01-01>": 0.7, "add a task": 0.3})
    backend = GLiNER2Backend(classifier=fake, schema_builder=fake_schema_builder)

    decision = backend.choice(STATE, "Which due date?", options)

    assert fake.calls[0][1]["labels"] == ("friday <Friday 2027-01-01>", "add a task")
    assert decision.options == options
    assert decision.probs == pytest.approx([0.7, 0.3])
    assert decision.choice == options[0]


def test_noul_uses_no_yes_labels_and_reads_probability_of_yes():
    fake = FakeClassifier({"no": 0.1877, "yes": 0.8123})
    backend = GLiNER2Backend(classifier=fake, schema_builder=fake_schema_builder)
    probability = backend.noul(STATE, "Is it a deletion?")

    assert probability == pytest.approx(0.8123)
    text, schema = fake.calls[0]
    assert text == '{"request":"delete the rent task"}'
    assert schema == {"task": "q", "question": "Is it a deletion?",
                      "labels": ("no", "yes"), "kind": "noul"}
    assert backend.trace[-1].options == ["no", "yes"]
    assert backend.trace[-1].probs == pytest.approx([0.1877, 0.8123])


@pytest.mark.parametrize("probabilities", [
    {"add a task": -0.1, "delete a task": 0.6, "rename a task": 0.5},
    {"add a task": 0.5, "delete a task": 0.5},
])
def test_rejects_invalid_model_answers(probabilities):
    backend = GLiNER2Backend(
        classifier=FakeClassifier(probabilities), schema_builder=fake_schema_builder
    )
    with pytest.raises(ValueError):
        backend.choice(STATE, "Which tool?", OPTIONS)


def test_rejects_option_counts_above_backend_limit():
    fake = FakeClassifier()
    backend = GLiNER2Backend(classifier=fake, schema_builder=fake_schema_builder)
    with pytest.raises(ValueError, match="2..64 options"):
        backend.choice(STATE, "q", [str(i) for i in range(65)])
    assert fake.calls == []


@pytest.mark.skipif(
    importlib.util.find_spec("gliner2") is None or not _weights_cached(),
    reason="gliner2 and its 1.95 GB checkpoint are not installed locally",
)
def test_real_gliner2_model_picks_the_clear_sentiment():
    backend = GLiNER2Backend()
    decision = backend.choice(
        "I love this product, it works perfectly and makes me happy.",
        "What is the sentiment?",
        ["positive", "negative", "neutral"],
    )
    assert decision.choice == "positive" and decision.confidence > 0.5
