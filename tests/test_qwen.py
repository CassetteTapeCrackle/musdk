import importlib.util
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from musdk.backends.qwen import (
    DEFAULT_MODEL,
    DEFAULT_REVISION,
    QwenBackend,
    build_messages,
)

VOCAB_SIZE = 5
LOG_NORMALIZER = math.log(math.exp(2.0) + VOCAB_SIZE - 1)
MATCHED = 2.0 - LOG_NORMALIZER
MISSED = -LOG_NORMALIZER


class FakeTokenizer:
    def __init__(self, option_ids: dict[str, list[int]], prefix_ids: tuple[int, ...] = (0,)):
        self.option_ids = option_ids
        self.prefix_ids = list(prefix_ids)
        self.template_calls: list[dict[str, object]] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_dict: bool,
    ) -> list[int]:
        self.template_calls.append({
            "messages": messages,
            "tokenize": tokenize,
            "add_generation_prompt": add_generation_prompt,
            "enable_thinking": enable_thinking,
            "return_dict": return_dict,
        })
        return list(self.prefix_ids)

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
        return list(self.option_ids[text])


class ControlledModel:
    """At row j the logit is 2 for token (j + 1) % 5 and 0 for every other token."""

    def __init__(self):
        self.calls: list[list[int]] = []

    def __call__(self, *, input_ids: object, attention_mask: object) -> object:
        sequence = list(input_ids[0])
        self.calls.append(sequence)
        rows = [
            [2.0 if token == (position + 1) % VOCAB_SIZE else 0.0 for token in range(VOCAB_SIZE)]
            for position in range(len(sequence))
        ]
        return SimpleNamespace(logits=[rows])


def expected_softmax(scores: list[float]) -> list[float]:
    top = max(scores)
    weights = [math.exp(score - top) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def make_backend(options: dict[str, list[int]]) -> tuple[QwenBackend, ControlledModel, FakeTokenizer]:
    model = ControlledModel()
    tokenizer = FakeTokenizer(options)
    return QwenBackend(model=model, tokenizer=tokenizer), model, tokenizer


@pytest.mark.parametrize(
    ("options", "option_tokens", "expected_scores"),
    [
        (["a", "b", "c"], [1, 2, 3], [2.0, 0.0, 0.0]),
        (["c", "a", "b"], [3, 1, 2], [0.0, 2.0, 0.0]),
    ],
)
def test_option_order_aligns_probabilities_with_options(options, option_tokens, expected_scores):
    backend, model, _ = make_backend({"a": [1], "b": [2], "c": [3]})

    decision = backend.choice({"request": "x"}, "Pick one", options)

    assert decision.probs == pytest.approx(expected_softmax(expected_scores))
    assert decision.choice == options[expected_scores.index(max(expected_scores))]
    assert model.calls == [[0, token_id] for token_id in option_tokens]


def test_probabilities_are_normalised_and_keep_decision_fields():
    backend, _, tokenizer = make_backend({"a": [1], "b": [2], "c": [3]})

    decision = backend.choice({"request": "x"}, "Pick one", ["a", "b", "c"])

    assert decision.probs == pytest.approx(expected_softmax([MATCHED, MISSED, MISSED]))
    assert sum(decision.probs) == pytest.approx(1.0)
    assert all(probability > 0 for probability in decision.probs)
    assert (decision.question, decision.options, decision.kind) == (
        "Pick one", ["a", "b", "c"], "choice"
    )
    assert decision.prompt_tokens == len(tokenizer.prefix_ids)
    assert backend.name == f"qwen:{DEFAULT_MODEL}@{DEFAULT_REVISION}"


@pytest.mark.parametrize(
    ("no_token", "yes_token", "p_yes"),
    [
        (2, 1, math.exp(2.0) / (math.exp(2.0) + 1.0)),
        (1, 2, 1.0 / (math.exp(2.0) + 1.0)),
    ],
)
def test_noul_reads_yes_from_second_option(no_token, yes_token, p_yes):
    backend, model, _ = make_backend({"no": [no_token], "yes": [yes_token]})

    probability = backend.noul({"request": "x"}, "Is it available?")
    decision = backend.trace[-1]

    assert probability == pytest.approx(p_yes)
    assert decision.options == ["no", "yes"]
    assert decision.probs == pytest.approx([1.0 - p_yes, p_yes])
    assert decision.kind == "noul"
    assert model.calls == [[0, no_token], [0, yes_token]]


def test_variable_length_options_score_each_continuation_token():
    backend, model, _ = make_backend({
        "one": [2],
        "one two": [1, 2],
        "two two two": [2, 2, 2],
    })
    options = ["one", "one two", "two two two"]

    decision = backend.choice({"request": "x"}, "Pick a length", options)

    scores = [MISSED, 2 * MATCHED, MATCHED + 2 * MISSED]
    assert decision.probs == pytest.approx(expected_softmax(scores))
    assert decision.choice == "one two"
    assert model.calls == [[0, 2], [0, 1, 2], [0, 2, 2, 2]]


def test_rejects_empty_options_and_options_without_tokens():
    backend, _, _ = make_backend({"": [], "yes": [1]})

    with pytest.raises(ValueError, match="2..64 options"):
        backend.choice({"request": "x"}, "Pick one", [])
    with pytest.raises(ValueError, match="no tokens"):
        backend.choice({"request": "x"}, "Pick one", ["", "yes"])


def test_prompt_contains_compact_state_question_and_exact_options():
    state = {"request": "delete the rent task", "tasks": [{"title": "rent"}]}
    question = "Which tool?"
    options = ["delete a task", "add a task"]
    messages = build_messages(state, question, options)

    assert [message["role"] for message in messages] == ["system", "user"]
    state_json = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    assert f"State: {state_json}" in messages[1]["content"]
    assert f"Question: {question}" in messages[1]["content"]
    assert messages[1]["content"].endswith("Options:\n- delete a task\n- add a task")

    backend, _, tokenizer = make_backend({"delete a task": [1], "add a task": [2]})
    backend.choice(state, question, options)

    assert tokenizer.template_calls == [{
        "messages": messages,
        "tokenize": True,
        "add_generation_prompt": True,
        "enable_thinking": False,
        "return_dict": False,
    }]


def _cached_qwen_available() -> bool:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("transformers") is None:
        return False
    hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    hub = Path(os.environ.get("HUGGINGFACE_HUB_CACHE", hf_home / "hub"))
    snapshot = hub / f"models--{DEFAULT_MODEL.replace('/', '--')}" / "snapshots" / DEFAULT_REVISION
    return snapshot.is_dir()


@pytest.mark.skipif(
    not _cached_qwen_available(),
    reason="Qwen3-0.6B weights, torch or transformers are not locally available",
)
def test_cached_qwen_weights_smoke():
    backend = QwenBackend()
    options = ["delete a task", "add a task"]

    decision = backend.choice({"request": "delete the rent task"}, "Which tool?", options)

    assert decision.choice in options
    assert sum(decision.probs) == pytest.approx(1.0)
