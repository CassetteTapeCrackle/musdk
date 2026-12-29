import importlib.util
import os
from pathlib import Path

import pytest

from musdk.backends.laya import MODEL_ID, REVISION, LayaBackend

STATE = {"request": "delete the rent task"}
OPTIONS = ["add a task", "delete a task", "rename a task"]


class FakeLayaAgent:
    def __init__(self, answer, usage=None):
        self.answer = answer
        self.usage = usage
        self.calls = []

    def predict(self, state, questions):
        self.calls.append((state, questions))
        result = {"answers": {"q": self.answer}}
        if self.usage is not None:
            result["usage"] = self.usage
        return result


def _weights_cached() -> bool:
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    cache = Path(os.environ.get("HF_HUB_CACHE", hf_home / "hub"))
    return (cache / f"models--{MODEL_ID.replace('/', '--')}" / "snapshots" / REVISION).is_dir()


def test_choice_sends_criteria_in_option_order_and_reads_usage():
    fake = FakeLayaAgent(
        {"probabilities": {"rename a task": 0.1, "add a task": 0.2, "delete a task": 0.7}},
        usage={"input_tokens": 42},
    )
    decision = LayaBackend(agent=fake).choice(STATE, "Which tool?", OPTIONS)

    state_seen, questions = fake.calls[0]
    assert state_seen == STATE
    assert questions == {"q": {"type": "choice", "instructions": "Which tool?",
                               "criteria": {option: None for option in OPTIONS}}}
    assert decision.options == OPTIONS
    assert decision.probs == pytest.approx([0.2, 0.7, 0.1])
    assert decision.prompt_tokens == 42


def test_choice_renormalizes_rounded_probabilities():
    fake = FakeLayaAgent(
        {"probabilities": {"add a task": 0.1666, "delete a task": 0.6667, "rename a task": 0.1666}}
    )
    decision = LayaBackend(agent=fake).choice(STATE, "Which tool?", OPTIONS)

    assert decision.probs == pytest.approx([0.1666 / 0.9999, 0.6667 / 0.9999, 0.1666 / 0.9999])
    assert sum(decision.probs) == pytest.approx(1.0)


def test_zero_rounded_probabilities_stay_positive_and_normalized():
    fake = FakeLayaAgent(
        {"probabilities": {"add a task": 1.0, "delete a task": 0.0, "rename a task": 0.0}}
    )
    decision = LayaBackend(agent=fake).choice(STATE, "Which tool?", OPTIONS)

    assert all(probability > 0 for probability in decision.probs)
    assert sum(decision.probs) == pytest.approx(1.0)
    assert decision.choice == "add a task"

    noul = LayaBackend(agent=FakeLayaAgent({"noul": 1.0})).noul(STATE, "Is it a deletion?")
    assert 0.0 < noul < 1.0


def test_noul_asks_a_noul_question_and_reads_probability_of_yes():
    fake = FakeLayaAgent({"noul": 0.8123})
    backend = LayaBackend(agent=fake)
    probability = backend.noul(STATE, "Is it a deletion?")

    assert probability == pytest.approx(0.8123)
    assert fake.calls[0][1] == {"q": {"type": "noul", "instructions": "Is it a deletion?"}}
    assert backend.trace[-1].options == ["no", "yes"]
    assert backend.trace[-1].probs == pytest.approx([0.1877, 0.8123])


@pytest.mark.parametrize("answer", [
    {"noul": 1.5},
    {"probabilities": {"add a task": 1.2, "delete a task": 0.5, "rename a task": 0.5}},
    {"probabilities": {"add a task": 0.5, "delete a task": 0.5}},
])
def test_rejects_invalid_model_answers(answer):
    backend = LayaBackend(agent=FakeLayaAgent(answer))
    with pytest.raises(ValueError):
        if "noul" in answer:
            backend.noul(STATE, "Is it a deletion?")
        else:
            backend.choice(STATE, "Which tool?", OPTIONS)


def test_rejects_option_counts_above_backend_limit():
    fake = FakeLayaAgent({})
    backend = LayaBackend(agent=fake)
    with pytest.raises(ValueError, match="2..64 options"):
        backend.choice(STATE, "q", [str(i) for i in range(65)])
    assert fake.calls == []


@pytest.mark.skipif(
    importlib.util.find_spec("laya") is None or not _weights_cached(),
    reason="laya and its 842 MB checkpoint are not installed locally",
)
def test_real_laya_model_picks_the_clear_option():
    decision = LayaBackend().choice(
        {"note": "The cat slept on the sofa all afternoon."},
        "Which animal is mentioned?",
        ["dog", "cat"],
    )
    assert decision.choice == "cat" and decision.confidence > 0.5
