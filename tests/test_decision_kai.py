from pathlib import Path

import pytest

from musdk.backends.decision_kai import DecisionKai

MODEL_DIR = Path(__file__).parents[1] / "models" / "decision-kai"
STATE = {"request": "delete the rent task"}
OPTIONS = ["add a task", "delete a task", "rename a task"]


class FakeKaiModel:
    def __init__(
        self,
        answer: dict | None = None,
        input_tokens: int = 21,
    ):
        self.answer = answer or {}
        self.input_tokens = input_tokens
        self.calls: list[tuple[object, dict]] = []

    def system_one(self, *, state, questions):
        self.calls.append((state, questions))
        return {
            "model": "Decision-2.0-Kai-0.6B",
            "answers": {"q": dict(self.answer)},
            "usage": {"input_tokens": self.input_tokens, "output_tokens": 0},
        }


def test_choice_sends_criteria_and_aligns_probabilities():
    model = FakeKaiModel({
        "type": "choice",
        "probabilities": {"rename a task": 0.2, "add a task": 0.1, "delete a task": 0.7},
    })

    decision = DecisionKai(model=model).choice(STATE, "Which tool?", OPTIONS)

    assert decision.options == OPTIONS
    assert decision.probs == pytest.approx([0.1, 0.7, 0.2])
    assert decision.choice == "delete a task"
    assert decision.kind == "choice"
    assert decision.prompt_tokens == 21
    assert model.calls == [
        (STATE, {"q": {
            "type": "choice",
            "instructions": "Which tool?",
            "criteria": {option: None for option in OPTIONS},
        }})
    ]


def test_choice_accepts_up_to_255_options():
    options = [f"option {i}" for i in range(255)]
    model = FakeKaiModel({
        "type": "choice",
        "probabilities": {option: 1 / 255 for option in options},
    })

    decision = DecisionKai(model=model).choice(STATE, "Which option?", options)

    assert len(decision.probs) == 255
    assert sum(decision.probs) == pytest.approx(1.0)
    assert len(model.calls[0][1]["q"]["criteria"]) == 255


def test_rejects_more_than_255_options_before_calling_the_model():
    model = FakeKaiModel()
    backend = DecisionKai(model=model)
    with pytest.raises(ValueError, match="2..255 options"):
        backend.choice(STATE, "q", [f"option {i}" for i in range(256)])
    assert model.calls == []


def test_noul_sends_noul_spec_and_returns_no_and_yes_probabilities():
    model = FakeKaiModel({"type": "noul", "noul": 0.35})

    decision = DecisionKai(model=model).choice(
        STATE, "Can the app do it?", ["no", "yes"], kind="noul"
    )

    assert decision.kind == "noul"
    assert decision.options == ["no", "yes"]
    assert decision.probs == pytest.approx([0.65, 0.35])
    assert decision.prompt_tokens == 21
    assert model.calls == [
        (STATE, {"q": {"type": "noul", "instructions": "Can the app do it?"}})
    ]


def test_noul_shortcut_reads_probability_of_yes():
    model = FakeKaiModel({"type": "noul", "noul": 0.35})
    backend = DecisionKai(model=model)

    assert backend.noul(STATE, "Is it done?") == pytest.approx(0.35)


def test_surfaces_max_length_exceeded_error_dict():
    model = FakeKaiModel({"type": "choice", "error": "max_length_exceeded"})
    backend = DecisionKai(model=model)

    with pytest.raises(ValueError, match="max_length_exceeded"):
        backend.choice(STATE, "Which tool?", OPTIONS)


def test_rejects_missing_option_in_probabilities():
    model = FakeKaiModel({
        "type": "choice",
        "probabilities": {"add a task": 0.5, "delete a task": 0.5},
    })
    backend = DecisionKai(model=model)

    with pytest.raises(ValueError, match="do not match the options"):
        backend.choice(STATE, "Which tool?", OPTIONS)


def test_rejects_duplicate_options_that_collapse_criteria():
    model = FakeKaiModel({"type": "choice", "probabilities": {"a": 0.5, "b": 0.5}})
    backend = DecisionKai(model=model)

    with pytest.raises(ValueError, match="do not match the options"):
        backend.choice(STATE, "q", ["a", "a"])


def test_rejects_response_without_answer():
    class BrokenModel:
        def system_one(self, *, state, questions):
            return {"answers": {}, "usage": {"input_tokens": 0}}

    backend = DecisionKai(model=BrokenModel())
    with pytest.raises(ValueError, match="no answer"):
        backend.choice(STATE, "Which tool?", OPTIONS)


def test_name_identifies_model_and_revision():
    backend = DecisionKai(model=FakeKaiModel())
    assert "Decision-2.0-Kai-0.6B" in backend.name and "cc7f30c" in backend.name


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="download Decision-2.0-Kai into models/decision-kai first")
def test_real_decision_kai_picks_the_obvious_tool():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    backend = DecisionKai(model_id=str(MODEL_DIR), revision=None)
    decision = backend.choice(
        {"request": "delete the rent task", "tasks": [{"id": 1, "title": "rent"}]},
        "Which tool should be called next?",
        ["add a task", "delete a task", "rename a task"],
    )
    assert decision.choice == "delete a task"
