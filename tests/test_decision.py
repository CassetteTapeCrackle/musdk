from pathlib import Path

import pytest

from musdk.backends.lexical import LexicalBackend
from musdk.runtime.decision import AnswerStore, Backend, Decision

STATE = {"request": "delete the rent task"}
OPTIONS = ["add a task", "delete a task", "rename a task"]


class CountingBackend(Backend):
    name = "counting"

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.calls = 0

    def _choice(self, state, question, options, kind):
        self.calls += 1
        return Decision(question, options, [0.1, 0.7, 0.2], kind, prompt_tokens=12)


def test_decision_exposes_its_best_option():
    decision = Decision("q", OPTIONS, [0.1, 0.7, 0.2])
    assert (decision.choice, decision.confidence) == ("delete a task", 0.7)


def test_stored_answers_replay_without_the_model(tmp_path: Path):
    path = tmp_path / "answers.jsonl"
    CountingBackend(answers=AnswerStore(path)).choice(STATE, "Which tool?", OPTIONS)

    replaying = CountingBackend(answers=AnswerStore(path))
    decision = replaying.choice(STATE, "Which tool?", OPTIONS)

    assert replaying.calls == 0
    assert decision.is_replayed and decision.probs == [0.1, 0.7, 0.2] and decision.prompt_tokens == 12


def test_changed_wording_is_asked_again(tmp_path: Path):
    path = tmp_path / "answers.jsonl"
    CountingBackend(answers=AnswerStore(path)).choice(STATE, "Which tool?", OPTIONS)
    backend = CountingBackend(answers=AnswerStore(path))
    backend.choice(STATE, "Which tool should run?", OPTIONS)
    assert backend.calls == 1


def test_noul_returns_probability_of_yes():
    assert CountingBackend().noul(STATE, "Is it a deletion?") == pytest.approx(0.7)


@pytest.mark.parametrize("options", [["only one"], [str(i) for i in range(65)]])
def test_rejects_option_counts_the_model_cannot_take(options):
    with pytest.raises(ValueError, match="2..64 options"):
        CountingBackend().choice(STATE, "q", options)


def test_lexical_prefers_the_option_sharing_rare_words():
    decision = LexicalBackend().choice(STATE, "Which tool?", OPTIONS)
    assert decision.choice == "delete a task"
    assert sum(decision.probs) == pytest.approx(1)
