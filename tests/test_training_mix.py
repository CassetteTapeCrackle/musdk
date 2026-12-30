"""Training-mix builder, on inline decision-example fixtures only."""

from __future__ import annotations

import json

import pytest

from musdk.tools import build_training_mix as training_mix


def example(request_id: str, request: str, category: str, **overrides):
    row = {
        "request_id": request_id,
        "category": category,
        "state": {"app": "todo", "request": request, "app_state": {"tasks": []}},
        "question": "Which tool should be called next for this request?",
        "options": ["complete_task: Mark done", "add_task: Add a task"],
        "kind": "choice",
        "label": "complete_task: Mark done",
        "label_index": 0,
    }
    row.update(overrides)
    return row


def test_default_balanced_mix_selects_equal_requests_per_category():
    examples = [
        example("c1", "mark buy milk as done", "complete_single"),
        example("c2", "delete the dentist task", "complete_single"),
        example("c3", "rename pay rent to lease", "complete_single"),
        example("m1", "complete buy milk and add call plumber", "multi_step"),
        example("m2", "add walk dog and delete call dentist", "multi_step"),
        example("v1", "set due date for dentist", "missing_value"),
        example("i1", "book a flight to Rome", "impossible"),
        example("i2", "send an email to manager", "impossible"),
    ]

    result = training_mix.build_mix(examples, training_mix.MixConfig())

    assert result.report["selected_requests"] == 4
    assert result.report["selected_requests_by_category"] == {
        "complete_single": 1, "multi_step": 1, "missing_value": 1, "impossible": 1,
    }
    assert result.report["counts_by_category"] == {
        "complete_single": 1, "multi_step": 1, "missing_value": 1, "impossible": 1,
    }
    assert result.report["counts_by_kind"] == {"choice": 4}
    assert len(result.rows) == 4
    assert sum(result.report["counts_by_request"].values()) == 4
    assert len(result.report["counts_by_request"]) == 4


def test_caps_and_weights_change_category_targets():
    examples = [
        example("c1", "mark buy milk as done", "complete_single"),
        example("c2", "delete the dentist task", "complete_single"),
        example("c3", "rename pay rent to lease", "complete_single"),
        example("c4", "reopen pay rent now", "complete_single"),
        example("m1", "complete buy milk and add call plumber", "multi_step"),
        example("m2", "add walk dog and delete call dentist", "multi_step"),
        example("v1", "set due date for dentist", "missing_value"),
        example("v2", "rename buy milk", "missing_value"),
        example("i1", "book a flight to Rome", "impossible"),
        example("i2", "send an email to manager", "impossible"),
    ]

    capped = training_mix.build_mix(
        examples, training_mix.MixConfig(category_caps={"complete_single": 1})
    )
    assert capped.report["selected_requests_by_category"] == {
        "complete_single": 1, "multi_step": 2, "missing_value": 2, "impossible": 2,
    }

    weighted = training_mix.build_mix(
        examples, training_mix.MixConfig(category_weights={
            "complete_single": 2.0, "multi_step": 1.0, "missing_value": 1.0, "impossible": 1.0,
        })
    )
    assert weighted.report["selected_requests_by_category"] == {
        "complete_single": 4, "multi_step": 2, "missing_value": 2, "impossible": 2,
    }


def test_dedupes_canonical_requests_near_duplicates_and_repeated_rows():
    duplicate_row = example("r1", "Mark  buy milk as done.", "complete_single")
    examples = [
        duplicate_row,
        example("r2", "mark buy milk as done.", "complete_single"),
        example("r3", "Mark buy milk as done!", "complete_single"),
        duplicate_row,
    ]

    result = training_mix.build_mix(examples, training_mix.MixConfig())

    assert [row["request_id"] for row in result.rows] == ["r1"]
    assert result.report["duplicates_removed"] == {
        "requests": 1, "near_duplicate_requests": 1, "rows": 1,
    }
    assert result.report["deduplicated_requests"] == 1


def test_oversamples_impossible_and_hard_requests_only():
    examples = [
        example("c1", "rename it to buy oat milk", "complete_single"),
        example("m1", "complete buy milk and add call plumber", "multi_step"),
        example("v1", "set due date for dentist", "missing_value"),
        example("i1", "book a flight to Rome", "impossible"),
    ]

    result = training_mix.build_mix(
        examples,
        training_mix.MixConfig(oversample_impossible=2.0, oversample_hard=2.0),
    )

    assert result.report["counts_by_category"] == {
        "complete_single": 2, "multi_step": 2, "missing_value": 1, "impossible": 2,
    }
    assert result.report["counts_by_request"] == {"c1": 2, "i1": 2, "m1": 2, "v1": 1}
    assert len(result.rows) == 7


def test_per_request_cap_is_deterministic_and_keeps_original_row_order():
    rows = [
        example("r1", "mark buy milk as done", "complete_single",
                question=f"Question number {index}?", label="complete_task: Mark done")
        for index in range(5)
    ]
    config = training_mix.MixConfig(max_per_request=2, seed=7)

    first = training_mix.build_mix(rows, config)
    second = training_mix.build_mix(rows, config)

    assert len(first.rows) == 2
    assert first.rows == second.rows
    assert first.report["counts_by_request"] == {"r1": 2}
    original_order = [f"Question number {index}?" for index in range(5)]
    positions = [original_order.index(row["question"]) for row in first.rows]
    assert positions == sorted(positions)


def test_cli_writes_generic_rows_and_prints_report_from_multiple_inputs(tmp_path, capsys):
    first = tmp_path / "first.jsonl"
    second = tmp_path / "second.jsonl"
    rows_first = [example("c1", "mark buy milk as done", "complete_single")]
    rows_second = [example("i1", "book a flight to Rome", "impossible")]
    first.write_text("".join(json.dumps(row) + "\n" for row in rows_first), encoding="utf-8")
    second.write_text("".join(json.dumps(row) + "\n" for row in rows_second), encoding="utf-8")
    out = tmp_path / "mix.jsonl"

    assert training_mix.main([str(first), str(second), "--out", str(out), "--seed", "3"]) == 0

    report = json.loads(capsys.readouterr().out)
    written = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert written == rows_first + rows_second
    assert report["output_rows"] == 2
    assert report["counts_by_category"] == {"complete_single": 1, "impossible": 1}
    assert report["counts_by_request"] == {"c1": 1, "i1": 1}


def test_cli_rejects_heldout_path_before_reading(tmp_path):
    missing = tmp_path / "heldout" / "examples.jsonl"

    with pytest.raises(SystemExit):
        training_mix.main([str(missing), "--out", str(tmp_path / "out.jsonl")])


def test_cli_fails_cleanly_on_invalid_example(tmp_path, capsys):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps(example("r1", "mark buy milk", "other")) + "\n", encoding="utf-8")
    out = tmp_path / "out.jsonl"

    assert training_mix.main([str(path), "--out", str(out)]) == 1
    assert "unknown category" in capsys.readouterr().err
    assert not out.exists()


def test_cli_rejects_mixed_case_heldout_path(tmp_path):
    with pytest.raises(SystemExit):
        training_mix.main([str(tmp_path / "HeldOut" / "e.jsonl"), "--out", str(tmp_path / "o.jsonl")])


def test_small_positive_weight_keeps_at_least_one_request():
    examples = [
        example(f"c{i}", f"mark task number {chr(97 + i) * 6} as done", "complete_single")
        for i in range(4)
    ] + [example("i1", "book a flight to Rome", "impossible")]
    config = training_mix.MixConfig(category_weights={
        "complete_single": 1.0, "multi_step": 0.0, "missing_value": 0.0, "impossible": 0.01,
    })

    result = training_mix.build_mix(examples, config)

    assert result.report["selected_requests_by_category"]["impossible"] == 1


def test_near_duplicate_detection_keeps_distinct_numeric_ids():
    examples = [
        example("r2", "delete bookmark 2", "complete_single"),
        example("r3", "delete bookmark 3", "complete_single"),
    ]

    result = training_mix.build_mix(examples, training_mix.MixConfig())

    assert result.report["duplicates_removed"]["near_duplicate_requests"] == 0
    assert result.report["deduplicated_requests"] == 2


def test_missing_category_and_heavy_downsampling_warn_on_stderr(tmp_path, capsys):
    rows = [example(f"c{i}", f"mark task {chr(97 + i) * 8} as done", "complete_single") for i in range(5)]
    rows.append(example("i1", "book a flight to Rome", "impossible"))
    path = tmp_path / "in.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    assert training_mix.main([str(path), "--out", str(tmp_path / "out.jsonl")]) == 0

    captured = capsys.readouterr()
    assert "category multi_step has no requests" in captured.err
    assert "category complete_single: dropped 4 of 5" in captured.err
    json.loads(captured.out)
