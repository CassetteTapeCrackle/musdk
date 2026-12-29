"""What every decision model offers the harness: one typed question, one probability per option.

Adapted from SystemOneAgents code/src/s1agent/backends/base.py
(github.com/eltzanis/SystemOneAgents, Apache-2.0). Kept: Decision, the backend contract and the
answer store. Dropped: threads, MCP metadata and answering a question in rounds (Bekko takes 64 options).

A backend never writes text. choice() takes a state (the request and the app snapshot), a question
and a finite list of options. A yes/no question is the same call over ("no", "yes") with kind "noul".
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

Kind = Literal["choice", "noul"]
State = dict[str, object]


@dataclass
class Decision:
    question: str
    options: list[str]
    probs: list[float]  # one per option, same order
    kind: Kind = "choice"
    latency_s: float = 0.0
    prompt_tokens: int = 0
    is_replayed: bool = False

    @property
    def index(self) -> int:
        return max(range(len(self.probs)), key=self.probs.__getitem__)

    @property
    def choice(self) -> str:
        return self.options[self.index]

    @property
    def confidence(self) -> float:
        return self.probs[self.index]


class AnswerStore:
    """Every answer of one model, one JSON line each, keyed by everything the model sees.

    A decision model is deterministic, so a recorded run can be replayed without the model: changing
    the compiler then only asks the model its new questions, and any run is recomputed on a laptop.
    """

    def __init__(self, path: Path):
        self.path = path
        self.saved: dict[str, dict] = {}
        if path.exists():
            for line in path.read_text().splitlines():
                if line.strip():
                    record = json.loads(line)
                    self.saved[record["key"]] = record

    @staticmethod
    def key(model: str, state: State, question: str, options: list[str], kind: Kind) -> str:
        seen = json.dumps([model, kind, state, question, options], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(seen.encode()).hexdigest()

    def get(self, key: str) -> dict | None:
        return self.saved.get(key)

    def put(self, key: str, decision: Decision) -> None:
        record = {"key": key, "probs": decision.probs, "prompt_tokens": decision.prompt_tokens}
        self.saved[key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a") as f:
            f.write(json.dumps(record) + "\n")


class Backend:
    """Subclasses implement _choice. choice() and noul() add the check, timing, store and trace."""

    name = "backend"
    max_options = 64

    def __init__(self, answers: AnswerStore | None = None):
        self.answers = answers
        self.trace: list[Decision] = []

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        raise NotImplementedError

    def choice(self, state: State, question: str, options: list[str], kind: Kind = "choice") -> Decision:
        if not 2 <= len(options) <= self.max_options:
            raise ValueError(f"{self.name}: a question needs 2..{self.max_options} options, got {len(options)}")
        start = time.perf_counter()
        decision = self._ask(state, question, list(options), kind)
        decision.latency_s = time.perf_counter() - start
        self.trace.append(decision)
        return decision

    def noul(self, state: State, question: str) -> float:
        """P(yes) of a yes/no question."""
        return self.choice(state, question, ["no", "yes"], kind="noul").probs[1]

    def _ask(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        if self.answers is None:
            return self._choice(state, question, options, kind)
        key = AnswerStore.key(self.name, state, question, options, kind)
        record = self.answers.get(key)
        if record is not None:
            return Decision(question, options, list(record["probs"]), kind, prompt_tokens=record["prompt_tokens"],
                            is_replayed=True)
        decision = self._choice(state, question, options, kind)
        self.answers.put(key, decision)
        return decision
