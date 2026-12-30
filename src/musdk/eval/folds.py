"""Deterministic stratified folds for the wide and wider dev request sets.

Each fold map assigns every dev request id to tuning, calibration or validation, stratified by
category. Assignment orders ids by sha256(seed:id) inside each category and fills fixed quotas, so
the same seed and dataset always produce the same split.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

FOLDS = ("tuning", "calibration", "validation")
_HELDOUT_MARKERS = ("heldout", "held-out")
CATEGORY_QUOTAS = {
    "complete_single": (36, 19, 21),
    "multi_step": (11, 6, 6),
    "missing_value": (12, 6, 7),
    "impossible": (11, 6, 6),
}
WIDER_CATEGORY_QUOTAS = {
    "complete_single": (36, 19, 21),
    "multi_step": (11, 6, 7),
    "missing_value": (11, 6, 6),
    "impossible": (11, 6, 7),
}


@dataclass(frozen=True)
class WideFolds:
    seed: int
    assignments: dict[str, str]
    counts: dict[str, object]

    def ids_in(self, fold: str) -> set[str]:
        if fold not in FOLDS:
            raise ValueError(f"unknown fold {fold!r}; choose from {', '.join(FOLDS)}")
        return {request_id for request_id, name in self.assignments.items() if name == fold}


def ensure_not_heldout(path: Path | str) -> Path:
    """Refuse a path that names or resolves into a heldout directory, through symlinks or `..`."""
    candidate = Path(path)
    for checked in (candidate, candidate.resolve(strict=False)):
        if any(marker in part.casefold() for part in checked.parts for marker in _HELDOUT_MARKERS):
            raise ValueError(f"refusing heldout path {candidate}")
    return candidate


def _reject_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate key {key!r}")
        result[key] = value
    return result


def _hash_key(seed: int, request_id: str) -> str:
    return hashlib.sha256(f"{seed}:{request_id}".encode()).hexdigest()


def _request_categories(dataset: object) -> dict[str, str]:
    if not isinstance(dataset, Mapping):
        raise ValueError("dataset must be a JSON object")  # noqa: TRY004
    requests = dataset.get("requests")
    if not isinstance(requests, list):
        raise ValueError("requests must be a list")  # noqa: TRY004
    categories: dict[str, str] = {}
    for index, raw in enumerate(requests):
        if not isinstance(raw, Mapping):
            raise ValueError(f"request {index} must be an object")  # noqa: TRY004
        request_id = raw.get("id")
        category = raw.get("category")
        if not isinstance(request_id, str) or not request_id:
            raise ValueError(f"request {index}: id must be a non-empty string")
        if request_id in categories:
            raise ValueError(f"duplicate request id {request_id!r}")
        if category not in CATEGORY_QUOTAS:
            raise ValueError(f"request {index} ({request_id}): unknown category {category!r}")
        categories[request_id] = str(category)
    return categories


def _counts(assignments: Mapping[str, str], categories_by_id: Mapping[str, str]) -> dict[str, object]:
    folds = Counter(assignments.values())
    by_category: dict[str, dict[str, int]] = {}
    for category in CATEGORY_QUOTAS:
        category_ids = [request_id for request_id, name in categories_by_id.items() if name == category]
        category_folds = Counter(assignments[request_id] for request_id in category_ids)
        by_category[category] = {
            "total": len(category_ids),
            **{fold: category_folds[fold] for fold in FOLDS},
        }
    return {
        "total": len(assignments),
        "folds": {fold: folds[fold] for fold in FOLDS},
        "by_category": by_category,
    }


DEFAULT_FRACTIONS = {"tuning": 0.5, "calibration": 0.25, "validation": 0.25}


def _fold_sizes(total: int, fractions: Mapping[str, float]) -> list[int]:
    """Split total across FOLDS by the largest-remainder method, so sizes always sum to total."""
    exact = [total * fractions[fold] for fold in FOLDS]
    sizes = [int(value) for value in exact]
    by_remainder = sorted(range(len(FOLDS)), key=lambda index: (sizes[index] - exact[index], index))
    for index in by_remainder[:total - sum(sizes)]:
        sizes[index] += 1
    return sizes


def assign_folds(dataset: object, seed: int = 0,
                 fractions: Mapping[str, float] | None = None) -> WideFolds:
    """Stratify every category of any dataset into FOLDS by fractions, with no fixed quotas."""
    shares = dict(DEFAULT_FRACTIONS if fractions is None else fractions)
    if set(shares) != set(FOLDS) or any(share < 0 for share in shares.values()):
        raise ValueError(f"fractions need a non-negative share for each of {', '.join(FOLDS)}")
    if abs(sum(shares.values()) - 1.0) > 1e-9:
        raise ValueError(f"fractions must sum to 1, got {sum(shares.values())}")
    categories_by_id = _request_categories(dataset)
    assigned: dict[str, str] = {}
    for category in CATEGORY_QUOTAS:
        ordered_ids = sorted(
            (request_id for request_id, name in categories_by_id.items() if name == category),
            key=lambda request_id: (_hash_key(seed, request_id), request_id),
        )
        start = 0
        for fold, count in zip(FOLDS, _fold_sizes(len(ordered_ids), shares), strict=True):
            for request_id in ordered_ids[start:start + count]:
                assigned[request_id] = fold
            start += count
    assignments = {request_id: assigned[request_id] for request_id in categories_by_id}
    return WideFolds(seed, assignments, _counts(assignments, categories_by_id))


def assign_wide_folds(dataset: object, seed: int = 0) -> WideFolds:
    categories_by_id = _request_categories(dataset)
    expected_by_category = {
        category: sum(quotas) for category, quotas in CATEGORY_QUOTAS.items()
    }
    actual_by_category = Counter(categories_by_id.values())
    for category, expected in expected_by_category.items():
        if actual_by_category[category] != expected:
            raise ValueError(
                f"category {category!r} has {actual_by_category[category]} requests, expected {expected}"
            )
    dataset_ids = list(categories_by_id)
    assigned: dict[str, str] = {}
    for category, quotas in CATEGORY_QUOTAS.items():
        ordered_ids = sorted(
            (request_id for request_id, name in categories_by_id.items() if name == category),
            key=lambda request_id: (_hash_key(seed, request_id), request_id),
        )
        start = 0
        for fold, count in zip(FOLDS, quotas, strict=True):
            for request_id in ordered_ids[start:start + count]:
                assigned[request_id] = fold
            start += count
    assignments = {request_id: assigned[request_id] for request_id in dataset_ids}
    return WideFolds(seed, assignments, _counts(assignments, categories_by_id))


def assign_wider_folds(dataset: object, existing: Mapping[str, str], seed: int = 0) -> WideFolds:
    categories_by_id = _request_categories(dataset)
    unknown = sorted(set(existing) - set(categories_by_id))
    if unknown:
        raise ValueError(f"existing folds contain unknown request ids: {unknown[:5]}")
    assigned: dict[str, str] = {}
    for request_id, fold in existing.items():
        if fold not in FOLDS:
            raise ValueError(f"request {request_id!r} has unknown fold {fold!r}")
        assigned[request_id] = fold
    for category, quotas in WIDER_CATEGORY_QUOTAS.items():
        new_ids = [
            request_id for request_id, name in categories_by_id.items()
            if name == category and request_id not in assigned
        ]
        expected = sum(quotas)
        if len(new_ids) != expected:
            raise ValueError(
                f"category {category!r} has {len(new_ids)} new requests, expected {expected}"
            )
        ordered_ids = sorted(new_ids, key=lambda request_id: (_hash_key(seed, request_id), request_id))
        start = 0
        for fold, count in zip(FOLDS, quotas, strict=True):
            for request_id in ordered_ids[start:start + count]:
                assigned[request_id] = fold
            start += count
    assignments = {request_id: assigned[request_id] for request_id in categories_by_id}
    return WideFolds(seed, assignments, _counts(assignments, categories_by_id))


def load_fold_map(path: Path | str, expected_ids: Iterable[str] | None = None) -> WideFolds:
    source = ensure_not_heldout(path)
    with source.open(encoding="utf-8") as file:
        raw = json.load(file, object_pairs_hook=_reject_duplicate_keys)
    if not isinstance(raw, Mapping):
        raise ValueError("fold map must be a JSON object")  # noqa: TRY004
    raw_assignments = raw.get("assignments")
    if not isinstance(raw_assignments, Mapping):
        raise ValueError("fold map needs an assignments object")  # noqa: TRY004
    assignments: dict[str, str] = {}
    for request_id, fold in raw_assignments.items():
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("fold map request ids must be non-empty strings")
        if fold not in FOLDS:
            raise ValueError(f"request {request_id!r} has unknown fold {fold!r}")
        assignments[str(request_id)] = str(fold)
    counts = raw.get("counts")
    if counts is not None:
        if not isinstance(counts, Mapping):
            raise ValueError("fold map counts must be an object")
        total = counts.get("total")
        if total is not None and total != len(assignments):
            raise ValueError(f"fold map counts total {total!r} does not match {len(assignments)} ids")
    if expected_ids is not None:
        expected = set(expected_ids)
        missing = sorted(expected - set(assignments))
        extra = sorted(set(assignments) - expected)
        if missing or extra:
            raise ValueError(
                f"fold map does not match dataset ids: missing {missing[:5]}, extra {extra[:5]}"
            )
    if counts is None:
        counts = {
            "total": len(assignments),
            "folds": {fold: sum(name == fold for name in assignments.values()) for fold in FOLDS},
        }
    seed = raw.get("seed", 0)
    if not isinstance(seed, int) or isinstance(seed, bool):
        raise ValueError("fold map seed must be an integer")  # noqa: TRY004
    return WideFolds(seed, assignments, dict(counts))


def dataset_ids(dataset: object) -> dict[str, str]:
    """Return id -> category for a dataset without requiring full eval schema validation."""
    return _request_categories(dataset)
