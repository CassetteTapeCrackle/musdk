"""Plain Qwen3-0.6B as a causal LM baseline, scoring each option as a continuation.

This is not a native decision model. It asks the chat model to pick an option, then compares the
teacher-forced log-probabilities of each option continuation.

Model: Qwen/Qwen3-0.6B at revision c1899de289a04d12100db370d81485cdf75e47ca, loaded lazily with
the Qwen3 chat template (enable_thinking=False). Prompt format is two chat messages:

  system: "Answer the question by repeating exactly one option. Reply with the option text only."
  user:
    State: <compact JSON of the state>
    Question: <question>
    Options:
    - <option 0>
    - <option 1>
    ...

Each option is tokenized on its own and appended to the rendered assistant prompt. Its score is
the sum of log-softmax probabilities of its token ids, taken from the logits of the preceding
positions. Scores become probabilities through a softmax over the options, keeping the option
order. For kind "noul" the options are ["no", "yes"], so probs[1] is P(yes).

Inference is deterministic: model.eval(), torch.no_grad(), one teacher-forced forward pass per
option, no sampling and no generation. Device defaults to CPU and dtype to float32. torch and
transformers are imported only when weights are loaded; tests inject a fake tokenizer and model.
"""

from __future__ import annotations

import json
import math
from typing import Protocol

from musdk.runtime.decision import Backend, Decision, Kind, State

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DTYPES = ("auto", "float32", "float16", "bfloat16")
SYSTEM_PROMPT = (
    "Answer the question by repeating exactly one option. Reply with the option text only."
)


class Tokenizer(Protocol):
    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool,
        add_generation_prompt: bool,
        enable_thinking: bool,
        return_dict: bool,
    ) -> list[int]: ...

    def encode(self, text: str, *, add_special_tokens: bool) -> list[int]: ...


class CausalLM(Protocol):
    def __call__(self, *, input_ids: object, attention_mask: object) -> object: ...


def build_messages(state: State, question: str, options: list[str]) -> list[dict[str, str]]:
    state_json = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    option_lines = "\n".join(f"- {option}" for option in options)
    user = f"State: {state_json}\nQuestion: {question}\nOptions:\n{option_lines}"
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def softmax(scores: list[float]) -> list[float]:
    top = max(scores)
    weights = [math.exp(score - top) for score in scores]
    total = sum(weights)
    return [weight / total for weight in weights]


def _log_probability(logits_row: list[float], token_id: int) -> float:
    top = max(logits_row)
    total = sum(math.exp(value - top) for value in logits_row)
    return logits_row[token_id] - top - math.log(total)


def _logits_rows(output: object) -> list[list[float]]:
    logits = getattr(output, "logits", output)
    if hasattr(logits, "tolist"):
        logits = logits.tolist()
    if not isinstance(logits, list) or not logits:
        raise ValueError("qwen: model returned no logits")
    if isinstance(logits[0], list) and logits[0] and isinstance(logits[0][0], list):
        return logits[0]
    return logits


def _resolve_dtype(torch_module: object, dtype: str) -> object:
    if dtype == "auto":
        return "auto"
    return getattr(torch_module, dtype)


def _load_pretrained(
    model_id: str, revision: str, device: str, dtype: str
) -> tuple[CausalLM, Tokenizer, object]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=_resolve_dtype(torch, dtype)
    )
    model.to(device)
    model.eval()
    return model, tokenizer, torch


class QwenBackend(Backend):
    def __init__(
        self,
        model: CausalLM | None = None,
        tokenizer: Tokenizer | None = None,
        model_id: str = DEFAULT_MODEL,
        revision: str = DEFAULT_REVISION,
        device: str = "cpu",
        dtype: str = "float32",
        **kwargs: object,
    ):
        super().__init__(**kwargs)
        if dtype not in DTYPES:
            raise ValueError(f"qwen: dtype must be one of {', '.join(DTYPES)}, got {dtype!r}")
        if (model is None) != (tokenizer is None):
            raise ValueError("qwen: pass both model and tokenizer, or neither")
        self.name = f"qwen:{model_id}@{revision}"
        self.device = device
        self._torch: object | None = None
        if model is None:
            model, tokenizer, self._torch = _load_pretrained(model_id, revision, device, dtype)
        self.model = model
        self.tokenizer = tokenizer

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        if not options:
            raise ValueError(f"{self.name}: a question needs at least one option")
        prefix_ids = self._prefix_ids(build_messages(state, question, options))
        if not prefix_ids:
            raise ValueError(f"{self.name}: tokenizer produced an empty prompt")
        scores = [self._option_score(prefix_ids, option) for option in options]
        return Decision(question, options, softmax(scores), kind, prompt_tokens=len(prefix_ids))

    def _prefix_ids(self, messages: list[dict[str, str]]) -> list[int]:
        ids = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
            return_dict=False,
        )
        return list(ids)

    def _option_score(self, prefix_ids: list[int], option: str) -> float:
        option_ids = list(self.tokenizer.encode(option, add_special_tokens=False))
        if not option_ids:
            raise ValueError(f"{self.name}: option {option!r} has no tokens")
        logits = self._model_logits(
            prefix_ids + option_ids, first_row=len(prefix_ids) - 1, row_count=len(option_ids)
        )
        return sum(
            _log_probability(logits[index], token_id)
            for index, token_id in enumerate(option_ids)
        )

    def _model_logits(
        self, input_ids: list[int], first_row: int, row_count: int
    ) -> list[list[float]]:
        if self._torch is None:
            output = self.model(input_ids=[input_ids], attention_mask=[[1] * len(input_ids)])
            return _logits_rows(output)[first_row: first_row + row_count]
        ids = self._torch.tensor([input_ids], dtype=self._torch.long, device=self.device)
        with self._torch.no_grad():
            output = self.model(input_ids=ids, attention_mask=self._torch.ones_like(ids))
        logits = getattr(output, "logits", output)
        return logits[0][first_row: first_row + row_count].tolist()
