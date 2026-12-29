"""A baseline without a model: each option is scored by its word overlap with the state and question.

Adapted from SystemOneAgents code/src/s1agent/backends/lexical.py
(github.com/eltzanis/SystemOneAgents, Apache-2.0).

A BM25-like sum over the option's stemmed words found in the state, weighted by how rare the word is
among the options, normalised by option length, then a softmax. No model, no GPU: it is the floor
every decision model must beat, and the backend the tests run on.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter

from musdk.runtime.decision import Backend, Decision, Kind, State

_WORD = re.compile(r"[a-z0-9]+")
STOP_WORDS = {
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "with", "by", "from", "as", "at",
    "is", "are", "be", "this", "that", "it", "its", "into", "via", "using", "use", "please", "can",
    "you", "me", "my", "i", "we", "our", "user", "request"
}


def words(text: str) -> list[str]:
    return [w for w in _WORD.findall(text.lower()) if w not in STOP_WORDS and len(w) > 1]


def _stem(word: str) -> str:
    for suffix in ("ation", "ing", "ies", "es", "s", "ed"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 4:
            return word[: -len(suffix)]
    return word


class LexicalBackend(Backend):
    name = "lexical"

    def __init__(self, sharpness: float = 3.0, **kwargs):
        super().__init__(**kwargs)
        self.sharpness = sharpness

    def _choice(self, state: State, question: str, options: list[str], kind: Kind) -> Decision:
        query = Counter(_stem(w) for w in words(json.dumps(state, ensure_ascii=False)))
        docs = [{_stem(w) for w in words(option)} for option in options]
        doc_freq = Counter(w for doc in docs for w in doc)
        n = len(options)
        scores = [
            sum(math.log(1 + n / doc_freq[w]) * min(query[w], 2) for w in doc if w in query) / math.sqrt(1 + len(doc))
            for doc in docs
        ]
        top = max(scores)
        weights = [math.exp(self.sharpness * (s - top)) for s in scores]
        total = sum(weights)
        return Decision(question, options, [w / total for w in weights], kind)
