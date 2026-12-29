from pathlib import Path

import pytest

from musdk.backends.tiny_jev import TinyJev

MODEL_DIR = Path(__file__).parents[1] / "models" / "tiny-jev"
STATE = {"request": "delete the rent task"}
OPTIONS = ["add a task", "delete a task", "rename a task"]


class FakeTokenizer:
    pass


class FakeTinyJevModel:
    def __init__(self, probabilities: dict[str, float] | None = None, p_yes: float = 0.8):
        self.probabilities = probabilities or {}
        self.p_yes = p_yes
        self.decide_calls: list[tuple[object, object, object]] = []
        self.noul_calls: list[tuple[object, object, str]] = []

    def decide(self, tokenizer, state, questions):
        self.decide_calls.append((tokenizer, state, questions))
        return [{"probabilities": dict(self.probabilities)}]

    def noul(self, tokenizer, state, question):
        self.noul_calls.append((tokenizer, state, question))
        return self.p_yes


def test_choice_aligns_probabilities_to_option_order():
    tokenizer = FakeTokenizer()
    model = FakeTinyJevModel({"delete a task": 0.7, "rename a task": 0.2, "add a task": 0.1})

    decision = TinyJev(tokenizer=tokenizer, model=model).choice(STATE, "Which tool?", OPTIONS)

    assert decision.options == OPTIONS
    assert decision.probs == pytest.approx([0.1, 0.7, 0.2])
    assert decision.choice == "delete a task"
    assert decision.kind == "choice"
    assert model.decide_calls == [
        (tokenizer, STATE, [{"kind": "choice", "instructions": "Which tool?", "criteria": OPTIONS}])
    ]


def test_choice_copies_options_so_the_caller_list_is_not_shared():
    options = list(OPTIONS)
    model = FakeTinyJevModel({"add a task": 0.2, "delete a task": 0.7, "rename a task": 0.1})
    backend = TinyJev(tokenizer=FakeTokenizer(), model=model)

    decision = backend.choice(STATE, "Which tool?", options)

    assert decision.options == OPTIONS
    assert decision.options is not options
    assert model.decide_calls[0][2][0]["criteria"] == OPTIONS


def test_noul_returns_no_and_yes_probabilities():
    tokenizer = FakeTokenizer()
    model = FakeTinyJevModel(p_yes=0.8)
    backend = TinyJev(tokenizer=tokenizer, model=model)

    decision = backend.choice(STATE, "Can the app do it?", ["no", "yes"], kind="noul")

    assert decision.kind == "noul"
    assert decision.options == ["no", "yes"]
    assert decision.probs == pytest.approx([0.2, 0.8])
    assert model.noul_calls == [(tokenizer, STATE, "Can the app do it?")]
    assert model.decide_calls == []


def test_noul_shortcut_reads_probability_of_yes():
    model = FakeTinyJevModel(p_yes=0.65)
    backend = TinyJev(tokenizer=FakeTokenizer(), model=model)

    assert backend.noul(STATE, "Is it done?") == pytest.approx(0.65)


def test_rejects_probabilities_for_other_options():
    model = FakeTinyJevModel({"add a task": 0.5, "delete a task": 0.5})
    backend = TinyJev(tokenizer=FakeTokenizer(), model=model)

    with pytest.raises(ValueError, match="do not match the options"):
        backend.choice(STATE, "Which tool?", OPTIONS)


def test_rejects_duplicate_options_that_collapse_probabilities():
    model = FakeTinyJevModel({"a": 0.5, "b": 0.5})
    backend = TinyJev(tokenizer=FakeTokenizer(), model=model)

    with pytest.raises(ValueError, match="do not match the options"):
        backend.choice(STATE, "q", ["a", "a"])


def test_name_identifies_model_and_revision():
    backend = TinyJev(tokenizer=FakeTokenizer(), model=FakeTinyJevModel())
    assert "Tiny-Jev" in backend.name and "62449fb" in backend.name


@pytest.mark.skipif(not MODEL_DIR.exists(), reason="download Tiny-Jev into models/tiny-jev first")
def test_real_tiny_jev_picks_the_obvious_tool():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    backend = TinyJev(model_id=str(MODEL_DIR), revision=None)
    decision = backend.choice(
        {"request": "delete the rent task", "tasks": [{"id": 1, "title": "rent"}]},
        "Which tool should be called next?",
        ["add a task", "delete a task", "rename a task"],
    )
    assert decision.choice == "delete a task"
