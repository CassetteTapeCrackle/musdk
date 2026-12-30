import io
import json
from urllib.error import HTTPError

import pytest

from musdk.apps.todo import STARTING_STATE, TOOLS
from musdk.eval.teacher import (
    build_prompt,
    main,
    parse_response,
    request_teacher,
    validate_record,
    validate_records,
)


def valid_dataset():
    return {
        "reference_date": "2026-12-28",
        "requests": [
            {
                "id": "teacher-001",
                "request": "Add 'buy oat milk' due tomorrow.",
                "category": "complete_single",
                "expected_outcome": "done",
                "expected_calls": [
                    {"tool": "add_task", "args": {"title": "buy oat milk", "due": "2026-12-29"}},
                ],
                "expected_pending": None,
                "expected_ask_for": [],
                "notes": "add with relative due date",
            },
            {
                "id": "teacher-002",
                "request": "Mark task 1 done and reopen task 3.",
                "category": "multi_step",
                "expected_outcome": "done",
                "expected_calls": [
                    {"tool": "complete_task", "args": {"task": 1}},
                    {"tool": "reopen_task", "args": {"task": 3}},
                ],
                "expected_pending": None,
                "expected_ask_for": [],
            },
            {
                "id": "teacher-003",
                "request": "Set a due date for task 1.",
                "category": "missing_value",
                "expected_outcome": "ask",
                "expected_calls": [],
                "expected_pending": {"tool": "set_due_date", "args": {"task": 1}},
                "expected_ask_for": ["due"],
            },
            {
                "id": "teacher-004",
                "request": "Email the plumber about the sink.",
                "category": "impossible",
                "expected_outcome": "decline",
                "expected_calls": [],
                "expected_pending": None,
                "expected_ask_for": [],
            },
        ],
    }


def test_build_prompt_describes_count_app_tools_state_schema_and_date_rules():
    prompt = build_prompt(6)
    assert "exactly 6 records" in prompt
    assert "2026-12-28" in prompt and "Monday" in prompt
    for tool in TOOLS:
        assert tool.name in prompt
        assert f"risk: {tool.risk}" in prompt
        for arg in tool.args:
            assert arg.name in prompt
    for task in STARTING_STATE.tasks:
        assert task.title in prompt
    for field in ("expected_calls", "expected_pending", "expected_ask_for", "category", "expected_outcome"):
        assert field in prompt
    assert "quoted(request)" in prompt and "date_candidates" in prompt


def test_build_prompt_keeps_the_todo_title_rule_wording():
    assert (
        "- Every title value must appear exactly in quoted(request) or phrases(request): put the "
        "title in quotes in the request, or write it as a short phrase of at most four words."
    ) in build_prompt(3)


def test_build_prompt_rejects_non_positive_count():
    with pytest.raises(ValueError, match="at least 1"):
        build_prompt(0)


def test_parse_response_reads_raw_json_array():
    records = valid_dataset()["requests"]
    assert parse_response(json.dumps(records)) == records


def test_parse_response_reads_object_with_requests_inside_prose_and_fence():
    dataset = valid_dataset()
    text = "Here is the dataset:\n```json\n" + json.dumps(dataset) + "\n```\nDone."
    assert parse_response(text) == dataset["requests"]


def test_parse_response_rejects_reply_without_requests():
    with pytest.raises(ValueError, match="no JSON"):
        parse_response("no json here")
    with pytest.raises(ValueError, match="list of objects"):
        parse_response('{"reference_date": "2026-12-28"}')
    with pytest.raises(ValueError, match="list of objects"):
        parse_response("[1, 2, 3]")


def test_valid_fixture_passes_dataset_and_record_validation():
    dataset = valid_dataset()
    assert validate_records(dataset) == []
    for record in dataset["requests"]:
        assert validate_record(record) == []


def test_validate_record_rejects_unknown_category_and_outcome_mismatch():
    record = valid_dataset()["requests"][0]
    record["expected_outcome"] = "ask"
    assert any("requires 'done'" in error for error in validate_record(record))
    record = valid_dataset()["requests"][0]
    record["category"] = "chat"
    assert any("category: must be one of" in error for error in validate_record(record))


def test_validate_record_enforces_call_counts_per_category():
    record = valid_dataset()["requests"][0]
    record["expected_calls"].append({"tool": "complete_task", "args": {"task": 2}})
    assert any("exactly 1 call" in error for error in validate_record(record))

    record = valid_dataset()["requests"][1]
    record["expected_calls"] = record["expected_calls"][:1]
    assert any("2 or 3 calls" in error for error in validate_record(record))

    record = valid_dataset()["requests"][3]
    record["expected_calls"] = [{"tool": "complete_task", "args": {"task": 2}}]
    assert any("expected_calls must be empty" in error for error in validate_record(record))


def test_validate_record_enforces_pending_and_ask_for_rules():
    record = valid_dataset()["requests"][0]
    record["expected_pending"] = {"tool": "complete_task", "args": {"task": 2}}
    assert any("expected_pending must be null" in error for error in validate_record(record))

    record = valid_dataset()["requests"][2]
    record["expected_pending"] = None
    assert any("expected_pending must be an object" in error for error in validate_record(record))

    record = valid_dataset()["requests"][2]
    record["expected_ask_for"] = ["task"]
    assert any("missing required arguments ['due']" in error for error in validate_record(record))


def test_validate_record_rejects_unknown_tools_args_and_missing_required_args():
    record = valid_dataset()["requests"][0]
    record["expected_calls"][0]["tool"] = "fly_to_moon"
    assert any("unknown tool 'fly_to_moon'" in error for error in validate_record(record))

    record = valid_dataset()["requests"][0]
    record["expected_calls"][0]["args"]["when"] = "2026-12-29"
    assert any("unknown argument(s) ['when']" in error for error in validate_record(record))

    record = valid_dataset()["requests"][0]
    record["expected_calls"] = [{"tool": "rename_task", "args": {"task": 1}}]
    assert any("missing required argument 'title'" in error for error in validate_record(record))


@pytest.mark.parametrize(("field", "value", "message"), [
    ("task", True, "must be an integer task id"),
    ("task", 99, "task id 99 is not in STARTING_STATE"),
    ("due", "tomorrow", "must be an ISO date string"),
    ("due", "2026-02-30", "invalid date"),
])
def test_validate_record_rejects_bad_argument_values(field, value, message):
    record = valid_dataset()["requests"][0] if field == "due" else valid_dataset()["requests"][1]
    if field == "task":
        record["expected_calls"] = [{"tool": "complete_task", "args": {"task": value}}]
    else:
        record["expected_calls"][0]["args"]["due"] = value
    assert any(message in error for error in validate_record(record))


def test_validate_record_accepts_unquoted_title_with_stop_and_action_words():
    record = valid_dataset()["requests"][0]
    record["request"] = "add call the plumber for tomorrow"
    record["expected_calls"][0]["args"] = {"title": "call the plumber", "due": "2026-12-29"}
    assert validate_record(record) == []


def test_validate_record_checks_date_and_title_candidate_coverage():
    record = valid_dataset()["requests"][0]
    record["expected_calls"][0]["args"]["due"] = "2026-12-30"
    assert any("not offered by date_candidates" in error for error in validate_record(record))

    record = valid_dataset()["requests"][0]
    record["expected_calls"][0]["args"]["title"] = "buy bread"
    assert any("not offered by quoted(request) or phrases(request)" in error for error in validate_record(record))

    record = valid_dataset()["requests"][0]
    record["request"] = "add buy oat milk next friday"
    record["expected_calls"][0]["args"] = {"title": "buy oat milk", "due": "2027-01-01"}
    assert validate_record(record) == []


def test_validate_record_replays_calls_against_starting_state_in_order():
    record = valid_dataset()["requests"][0]
    record["expected_calls"] = [{"tool": "complete_task", "args": {"task": 3}}]
    assert any("replay failed: task 3 is already done" in error for error in validate_record(record))

    record = valid_dataset()["requests"][1]
    record["expected_calls"] = [
        {"tool": "complete_task", "args": {"task": 1}},
        {"tool": "complete_task", "args": {"task": 1}},
    ]
    assert any("replay failed: task 1 is already done" in error for error in validate_record(record))


def test_validate_record_checks_pending_known_values():
    record = valid_dataset()["requests"][2]
    record["expected_pending"] = {"tool": "set_due_date", "args": {"task": 99}}
    errors = validate_record(record)
    assert any("task id 99 is not in STARTING_STATE" in error for error in errors)


def test_validate_records_checks_reference_date_and_unique_ids():
    dataset = valid_dataset()
    dataset["reference_date"] = "2026-12-27"
    assert any("reference_date" in error for error in validate_records(dataset))

    dataset = valid_dataset()
    dataset["requests"][1]["id"] = dataset["requests"][0]["id"]
    errors = validate_records(dataset)
    assert any("duplicate id" in error for error in errors)


def test_main_validates_files_and_prints_prompt(tmp_path, capsys):
    path = tmp_path / "dataset.json"
    path.write_text(json.dumps(valid_dataset()), encoding="utf-8")
    assert main(["--validate", str(path)]) == 0
    assert "Valid: 4 requests" in capsys.readouterr().out

    dataset = valid_dataset()
    dataset["requests"][0]["id"] = ""
    path.write_text(json.dumps(dataset), encoding="utf-8")
    assert main(["--validate", str(path)]) == 1
    assert "id: must be a non-empty string" in capsys.readouterr().err

    assert main(["--print-prompt", "--count", "3"]) == 0
    assert "exactly 3 records" in capsys.readouterr().out


def test_validate_record_lets_a_later_call_use_an_item_an_earlier_call_created():
    record = valid_dataset()["requests"][1]
    record["category"] = "multi_step"
    record["request"] = "add 'plan trip' then mark it done"
    record["expected_calls"] = [
        {"tool": "add_task", "args": {"title": "plan trip"}},
        {"tool": "complete_task", "args": {"task": 5}},
    ]
    assert validate_record(record) == []

    record["expected_calls"][1]["args"]["task"] = 6
    assert any("task id 6 is not in the state after the earlier calls" in error
               for error in validate_record(record))


def test_prompt_grammar_and_replay_rule():
    prompt = build_prompt(2)
    assert "for the to-do list app." in prompt
    assert "Every due date must be" in prompt
    assert "date date" not in prompt
    assert "A later call may use an id or name that an earlier call" in prompt


def test_help_names_the_musdk_teacher_command(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "usage: musdk teacher" in capsys.readouterr().out


def test_request_teacher_reports_a_truncated_http_error_body(monkeypatch):
    def fail(*_args, **_kwargs):
        raise HTTPError("http://x", 429, "Too Many Requests", {}, io.BytesIO(b"quota exceeded " + b"x" * 2000))

    monkeypatch.setattr("musdk.eval.teacher.urlopen", fail)
    with pytest.raises(ValueError, match="HTTP 429 Too Many Requests: quota exceeded") as error:
        request_teacher("prompt", "http://x", "model", "key")
    assert len(str(error.value)) < 600
    assert str(error.value).endswith("...")


def generate_args(out, count="4"):
    return ["--generate", "--count", count, "--out", str(out), "--base-url", "http://x", "--model", "m"]


def test_generate_writes_the_dataset_when_the_reply_is_valid(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TEACHER_API_KEY", "key")
    monkeypatch.setattr("musdk.eval.teacher.request_teacher",
                        lambda *_args: json.dumps(valid_dataset()))
    out = tmp_path / "out" / "data.json"
    assert main(generate_args(out)) == 0
    assert json.loads(out.read_text(encoding="utf-8")) == valid_dataset()
    assert not out.with_name("data.json.raw.txt").exists()


@pytest.mark.parametrize("reply", [
    "no json at all",
    json.dumps({"reference_date": "2026-12-28", "requests": valid_dataset()["requests"][:2]}),
    json.dumps({**valid_dataset(), "reference_date": "2026-01-01"}),
])
def test_generate_keeps_a_rejected_paid_reply_in_a_raw_file(tmp_path, monkeypatch, capsys, reply):
    monkeypatch.setenv("TEACHER_API_KEY", "key")
    monkeypatch.setattr("musdk.eval.teacher.request_teacher", lambda *_args: reply)
    out = tmp_path / "data.json"
    assert main(generate_args(out)) == 1
    raw = tmp_path / "data.json.raw.txt"
    assert raw.read_text(encoding="utf-8") == reply
    assert not out.exists()
    assert str(raw) in capsys.readouterr().err


def test_generate_keeps_a_reply_that_fails_validation(tmp_path, monkeypatch, capsys):
    dataset = valid_dataset()
    dataset["requests"][0]["id"] = ""
    reply = json.dumps(dataset)
    monkeypatch.setenv("TEACHER_API_KEY", "key")
    monkeypatch.setattr("musdk.eval.teacher.request_teacher", lambda *_args: reply)
    assert main(generate_args(tmp_path / "data.json")) == 1
    assert (tmp_path / "data.json.raw.txt").read_text(encoding="utf-8") == reply


def test_validate_and_generate_refuse_heldout_paths(tmp_path, monkeypatch, capsys):
    assert main(["--validate", str(tmp_path / "heldout" / "dataset.json")]) == 1
    assert "refusing heldout path" in capsys.readouterr().err
    monkeypatch.setenv("TEACHER_API_KEY", "key")
    calls = []
    monkeypatch.setattr("musdk.eval.teacher.request_teacher", lambda *_args: calls.append(1) or "")
    assert main(generate_args(tmp_path / "held-out" / "data.json")) == 1
    assert "refusing heldout path" in capsys.readouterr().err
    assert calls == []
