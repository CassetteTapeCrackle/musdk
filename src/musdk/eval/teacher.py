"""Teacher data pipeline for each app: prompt building, response parsing and label validation.

It builds prompts from the app definition and starting state, parses teacher JSON replies, and
validates records against the app's tools and run function. It never reads dev or heldout dataset files.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import date
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from musdk.contract import registry
from musdk.contract.registry import AppSpec, get_app, resolve_app
from musdk.contract.schema import AppError, Arg, Tool
from musdk.eval.folds import ensure_not_heldout
from musdk.runtime.compiler import value_options
from musdk.runtime.dates import date_candidates

REFERENCE_DATE = date(2026, 12, 28)
CATEGORY_OUTCOMES = {
    "complete_single": "done",
    "multi_step": "done",
    "missing_value": "ask",
    "impossible": "decline",
}
_ISO_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")

_SCHEMA_SKELETON = """{
  "reference_date": "2026-12-28",
  "requests": [
    {
      "id": "<unique id>",
      "request": "<natural user text>",
      "category": "complete_single | multi_step | missing_value | impossible",
      "expected_outcome": "done | ask | decline",
      "expected_calls": [{"tool": "<tool name>", "args": {"<arg>": "<value>"}}],
      "expected_pending": {"tool": "<tool name>", "args": {"<arg>": "<value>"}},
      "expected_ask_for": ["<arg name>"],
      "notes": "<short optional note>"
    }
  ]
}"""


def build_prompt(count: int, app: AppSpec | str | None = None) -> str:
    """Describe the app, its starting state and the shared record schema for a teacher model."""
    if count < 1:
        raise ValueError("count must be at least 1")
    spec = resolve_app(app)
    tools = "\n".join(_format_tool(tool) for tool in spec.app.tools)
    state_heading, state = spec.teacher_state()
    arg_rules = _arg_type_rules(spec)
    extra_rules = "\n".join(rule for rule in (_date_rule(spec), _text_rule(spec)) if rule)
    reference_rule = "Reference date: 2026-12-28 (Monday)."
    if _arg_names_by_kind(spec).get("date"):
        reference_rule += " Resolve every relative date in a request against this date."
    return f"""You generate labelled user requests for the {spec.app.name} app.

App tools:
{tools}

{state_heading}
{state}

{reference_rule}

Return exactly one JSON object with "reference_date": "2026-12-28" and a "requests" list of exactly {count} records in this schema:
{_SCHEMA_SKELETON}

Rules for each record:
- id is unique within the batch.
- request is natural user text.
- category and expected_outcome pair as follows:
  - complete_single with expected_outcome "done": exactly 1 call in expected_calls, expected_pending null, expected_ask_for [].
  - multi_step with expected_outcome "done": 2 or 3 calls in expected_calls in execution order, expected_pending null, expected_ask_for [].
  - missing_value with expected_outcome "ask": expected_calls [], expected_pending an object with the tool and any arguments already known, expected_ask_for listing every missing required argument name.
  - impossible with expected_outcome "decline": expected_calls [], expected_pending null, expected_ask_for [].
- expected_calls and expected_pending args use the exact argument names and types listed for the tool above. {arg_rules}
{extra_rules}
- Every expected_calls sequence must replay successfully in order from STARTING_STATE with {spec.name}.run. A later call may use an id or name that an earlier call in the same sequence created.
- notes is an optional short string.
- Cover a realistic mix of the four categories, tool risks and arguments.

Return JSON only, with no prose outside the JSON object."""


def _arg_names_by_kind(spec: AppSpec) -> dict[str, list[str]]:
    names: dict[str, list[str]] = {}
    for tool in spec.app.tools:
        for arg in tool.args:
            kind_names = names.setdefault(arg.kind, [])
            if arg.name not in kind_names:
                kind_names.append(arg.name)
    return names


def _kind_description(spec: AppSpec, kind: str, *, plural: bool) -> str:
    if kind == "date":
        return "ISO date strings YYYY-MM-DD" if plural else "an ISO date string YYYY-MM-DD"
    if kind == "text":
        return "text"
    values = spec.item_values(kind, spec.starting_state)
    sample = values[0] if values else None
    if _is_int(sample):
        return (f"integer {kind} ids in STARTING_STATE" if plural
                else f"the integer id of a {kind} in STARTING_STATE")
    if isinstance(sample, str):
        return f"{kind} names in STARTING_STATE" if plural else f"a {kind} name in STARTING_STATE"
    return f"{kind} values in STARTING_STATE" if plural else f"a {kind} value in STARTING_STATE"


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _arg_type_rules(spec: AppSpec) -> str:
    names_by_kind = _arg_names_by_kind(spec)
    parts = []
    for kind in (*spec.app.item_options, "date", "text"):
        names = names_by_kind.get(kind)
        if not names:
            continue
        if len(names) == 1:
            parts.append(f"{names[0]} is {_kind_description(spec, kind, plural=False)}")
        else:
            parts.append(f"{', '.join(names)} are {_kind_description(spec, kind, plural=True)}")
    return ". ".join(parts) + "."


def _date_rule(spec: AppSpec) -> str:
    names = _arg_names_by_kind(spec).get("date")
    if not names:
        return ""
    subject = (names[0] if "date" in names[0] else f"{names[0]} date") if len(names) == 1 else f"date argument ({', '.join(names)})"
    return (
        f"- Every {subject} must be one that date_candidates(request, 2026-12-28) returns for that "
        'request. Write dates in forms the parser reads: weekday names, today, tonight, tomorrow, '
        'the day after tomorrow, "in N days", "in N weeks", ISO dates, day-month dates, '
        "month-day dates, or slash dates."
    )


def _text_rule(spec: AppSpec) -> str:
    names = _arg_names_by_kind(spec).get("text")
    if not names:
        return ""
    if len(names) == 1:
        return (
            f"- Every {names[0]} value must appear exactly in quoted(request) or phrases(request): put the "
            f"{names[0]} in quotes in the request, or write it as a short phrase of at most four words."
        )
    return (
        f"- Every text argument value ({', '.join(names)}) must appear exactly in quoted(request) or "
        "phrases(request): put the value in quotes in the request, or write it as a short phrase of at "
        "most four words."
    )


def _format_tool(tool: Tool) -> str:
    args = ", ".join(_format_arg(arg) for arg in tool.args)
    return f"- {tool.name} (risk: {tool.risk}): {tool.description} Arguments: {args}."


def _format_arg(arg: Arg) -> str:
    requirement = "required" if arg.is_required else "optional"
    return f"{arg.name} ({arg.kind}, {requirement})"


def parse_response(text: str, app: AppSpec | str | None = None) -> list[dict]:
    """Extract the requests list from a teacher reply containing a JSON array or an object with requests."""
    resolve_app(app)
    return _extract_payload(text)[0]


def _extract_payload(text: str) -> tuple[list[dict], object]:
    """The requests list of a teacher reply and the JSON value that held it."""
    decoder = json.JSONDecoder()
    index = 0
    saw_wrong_shape = False
    while index < len(text):
        if text[index] not in "[{":
            index += 1
            continue
        try:
            payload, end = decoder.raw_decode(text, index)
        except json.JSONDecodeError:
            index += 1
            continue
        requests = _requests_from_payload(payload)
        if requests is not None:
            return requests, payload
        saw_wrong_shape = True
        index = end
    if saw_wrong_shape:
        raise ValueError("teacher JSON must be a list of objects or an object with a 'requests' list")
    raise ValueError("teacher response contains no JSON list or object with 'requests'")


def _requests_from_payload(payload: object) -> list[dict] | None:
    if isinstance(payload, list):
        return payload if all(isinstance(item, dict) for item in payload) else None
    if isinstance(payload, dict):
        requests = payload.get("requests")
        if isinstance(requests, list) and all(isinstance(item, dict) for item in requests):
            return requests
    return None


def validate_record(
    record: object, reference_date: date = REFERENCE_DATE, app: AppSpec | str | None = None
) -> list[str]:
    """Return every schema, label, candidate and replay error for one request record."""
    spec = resolve_app(app)
    if not isinstance(record, dict):
        return ["record: must be a JSON object"]
    errors: list[str] = []
    record_id = record.get("id")
    if not isinstance(record_id, str) or not record_id.strip():
        errors.append("id: must be a non-empty string")
    request = record.get("request")
    request_text: str | None = None
    if not isinstance(request, str) or not request.strip():
        errors.append("request: must be a non-empty string")
    else:
        request_text = request
    notes = record.get("notes")
    if notes is not None and not isinstance(notes, str):
        errors.append("notes: must be a string when present")
    category = record.get("category")
    is_category_valid = isinstance(category, str) and category in CATEGORY_OUTCOMES
    if not is_category_valid:
        errors.append(f"category: must be one of {', '.join(CATEGORY_OUTCOMES)}")
    expected_outcome = record.get("expected_outcome")
    if expected_outcome not in ("done", "ask", "decline"):
        errors.append("expected_outcome: must be one of done, ask, decline")
    elif is_category_valid and expected_outcome != CATEGORY_OUTCOMES[category]:
        required = CATEGORY_OUTCOMES[category]
        errors.append(f"expected_outcome: category {category} requires {required!r}, got {expected_outcome!r}")
    expected_calls = record.get("expected_calls")
    if not isinstance(expected_calls, list):
        errors.append("expected_calls: must be a list")
        expected_calls = []
    expected_pending = record.get("expected_pending")
    pending_errors, pending_tool, pending_args = _validate_pending(
        expected_pending, request_text, reference_date, spec
    )
    errors += pending_errors
    ask_for = record.get("expected_ask_for")
    if not isinstance(ask_for, list) or not all(isinstance(name, str) and name for name in ask_for):
        errors.append("expected_ask_for: must be a list of argument names")
        ask_for = []
    elif len(set(ask_for)) != len(ask_for):
        errors.append("expected_ask_for: must not repeat argument names")
    errors += _validate_calls(expected_calls, request_text, reference_date, spec)
    if is_category_valid:
        errors += _validate_category_rules(
            category, expected_calls, expected_pending, pending_tool, pending_args, ask_for
        )
    return errors


def _validate_category_rules(
    category: str,
    expected_calls: list[object],
    expected_pending: object,
    pending_tool: Tool | None,
    pending_args: dict[str, object],
    ask_for: list[str],
) -> list[str]:
    errors: list[str] = []
    call_count = len(expected_calls)
    if category == "complete_single":
        if call_count != 1:
            errors.append("complete_single: expected_calls must have exactly 1 call")
        if expected_pending is not None:
            errors.append("complete_single: expected_pending must be null")
        if ask_for:
            errors.append("complete_single: expected_ask_for must be empty")
    elif category == "multi_step":
        if not 2 <= call_count <= 3:
            errors.append("multi_step: expected_calls must have 2 or 3 calls")
        if expected_pending is not None:
            errors.append("multi_step: expected_pending must be null")
        if ask_for:
            errors.append("multi_step: expected_ask_for must be empty")
    elif category == "impossible":
        if call_count != 0:
            errors.append("impossible: expected_calls must be empty")
        if expected_pending is not None:
            errors.append("impossible: expected_pending must be null")
        if ask_for:
            errors.append("impossible: expected_ask_for must be empty")
    elif category == "missing_value":
        if call_count != 0:
            errors.append("missing_value: expected_calls must be empty")
        if expected_pending is None:
            errors.append("missing_value: expected_pending must be an object")
        elif not ask_for:
            errors.append("missing_value: expected_ask_for must name at least one missing argument")
        if pending_tool is not None:
            missing = [arg.name for arg in pending_tool.args if arg.is_required and arg.name not in pending_args]
            if set(ask_for) != set(missing):
                errors.append(
                    f"missing_value: expected_ask_for must list the missing required arguments {missing} "
                    f"of {pending_tool.name}"
                )
    return errors


def _validate_calls(
    calls: list[object], request_text: str | None, reference_date: date, spec: AppSpec
) -> list[str]:
    """Validate each call against the state the earlier calls left, so a later call may use an item an
    earlier one created. A call that fails validation or replay ends the replay."""
    errors: list[str] = []
    state = spec.starting_state
    is_replaying = True
    for index, call in enumerate(calls):
        label = f"expected_calls[{index}]"
        if not isinstance(call, dict):
            errors.append(f"{label}: must be a JSON object")
            continue
        if "tool" not in call or "args" not in call:
            errors.append(f"{label}: must have 'tool' and 'args'")
            continue
        tool_name = call["tool"]
        args = call["args"]
        if not isinstance(tool_name, str) or tool_name not in spec.tools_by_name:
            errors.append(f"{label}.tool: unknown tool {tool_name!r}")
            continue
        if not isinstance(args, dict):
            errors.append(f"{label}.args: must be a JSON object")
            continue
        tool = spec.tools_by_name[tool_name]
        call_errors = _validate_args(
            tool, args, label, request_text, reference_date, spec, state, require_required=True,
            state_name="STARTING_STATE" if index == 0 else "the state after the earlier calls",
        )
        if call_errors:
            errors += call_errors
            is_replaying = False
            continue
        if is_replaying:
            state, replay_error = _replay_call(state, tool, args, index, spec)
            if replay_error:
                errors.append(replay_error)
                is_replaying = False
    return errors


def _validate_pending(
    pending: object, request_text: str | None, reference_date: date, spec: AppSpec
) -> tuple[list[str], Tool | None, dict[str, object]]:
    if pending is None:
        return [], None, {}
    if not isinstance(pending, dict):
        return ["expected_pending: must be an object or null"], None, {}
    if "tool" not in pending or "args" not in pending:
        return ["expected_pending: must have 'tool' and 'args'"], None, {}
    tool_name = pending["tool"]
    args = pending["args"]
    if not isinstance(tool_name, str) or tool_name not in spec.tools_by_name:
        return [f"expected_pending.tool: unknown tool {tool_name!r}"], None, {}
    tool = spec.tools_by_name[tool_name]
    if not isinstance(args, dict):
        return ["expected_pending.args: must be a JSON object"], tool, {}
    errors = _validate_args(
        tool, args, "expected_pending", request_text, reference_date, spec, spec.starting_state,
        require_required=False
    )
    return errors, tool, args


def _validate_args(
    tool: Tool,
    args: dict[str, object],
    label: str,
    request_text: str | None,
    reference_date: date,
    spec: AppSpec,
    state: object,
    *,
    require_required: bool,
    state_name: str = "STARTING_STATE",
) -> list[str]:
    errors: list[str] = []
    allowed_names = {arg.name for arg in tool.args}
    unknown = [name for name in args if name not in allowed_names]
    if unknown:
        errors.append(f"{label}.args: unknown argument(s) {unknown} for {tool.name}")
    for arg in tool.args:
        if arg.name not in args:
            if require_required and arg.is_required:
                errors.append(f"{label}.args: missing required argument {arg.name!r}")
            continue
        errors += _validate_arg_value(
            arg, args[arg.name], f"{label}.args.{arg.name}", request_text, reference_date, spec, state,
            state_name,
        )
    return errors


def _validate_arg_value(
    arg: Arg, value: object, label: str, request_text: str | None, reference_date: date, spec: AppSpec,
    state: object, state_name: str,
) -> list[str]:
    if arg.kind in spec.app.item_options:
        return _validate_item_value(spec, arg.kind, value, label, state, state_name)
    if arg.kind == "text":
        if not isinstance(value, str) or not value.strip():
            return [f"{label}: must be a non-empty string"]
        if value != value.strip():
            return [f"{label}: text {value!r} must not have leading or trailing whitespace"]
        if request_text is not None:
            offered = value_options(arg, request_text, state, reference_date,
                                    spec.app.item_options, spec.app.hints)
            if value not in [text for _, text in offered]:
                return [f"{label}: {arg.name} {value!r} is not offered by quoted(request) or phrases(request)"]
        return []
    if arg.kind == "date":
        if not isinstance(value, str) or not _ISO_DATE.match(value):
            return [f"{label}: must be an ISO date string YYYY-MM-DD, got {value!r}"]
        try:
            parsed = date.fromisoformat(value)
        except ValueError:
            return [f"{label}: invalid date {value!r}"]
        if request_text is not None:
            offered = [day for _, day in date_candidates(request_text, reference_date)]
            if parsed not in offered:
                return [f"{label}: date {value} is not offered by date_candidates(request)"]
        return []
    return [f"{label}: unsupported argument kind {arg.kind!r}"]


def _validate_item_value(spec: AppSpec, kind: str, value: object, label: str, state: object,
                         state_name: str) -> list[str]:
    values = spec.item_values(kind, state)
    if values and type(value) is not type(values[0]):
        return [f"{label}: must be {_item_value_phrase(kind, values[0])}"]
    if value not in values:
        item = f"{kind} id {value}" if _is_int(value) else f"{kind} {value!r}"
        return [f"{label}: {item} is not in {state_name}"]
    return []


def _item_value_phrase(kind: str, sample: object) -> str:
    if _is_int(sample):
        return f"an integer {kind} id"
    if isinstance(sample, str):
        return f"a non-empty string {kind} name"
    return f"a {type(sample).__name__} {kind} value"


def _replay_call(
    state: object, tool: Tool, args: dict[str, object], index: int, spec: AppSpec
) -> tuple[object, str | None]:
    converted = {
        arg.name: date.fromisoformat(args[arg.name]) if arg.kind == "date" else args[arg.name]
        for arg in tool.args if arg.name in args
    }
    try:
        return spec.app.run(state, tool.name, converted), None
    except AppError as error:
        return state, f"expected_calls[{index}]: replay failed: {error}"


def validate_records(dataset: object, app: AppSpec | str | None = None) -> list[str]:
    """Return every error in a dataset object, including duplicate ids and reference_date."""
    spec = resolve_app(app)
    if not isinstance(dataset, dict):
        return ["dataset: must be a JSON object"]
    errors: list[str] = []
    expected_reference_date = REFERENCE_DATE.isoformat()
    if dataset.get("reference_date") != expected_reference_date:
        errors.append(f"reference_date: must be {expected_reference_date!r}")
    requests = dataset.get("requests")
    if not isinstance(requests, list):
        errors.append("requests: must be a list")
        return errors
    seen_ids: dict[str, int] = {}
    for index, record in enumerate(requests):
        prefix = f"requests[{index}]"
        if isinstance(record, dict) and isinstance(record.get("id"), str):
            record_id = record["id"]
            if record_id in seen_ids:
                first = seen_ids[record_id]
                errors.append(f"{prefix} (id {record_id}): duplicate id, first seen at requests[{first}]")
            else:
                seen_ids[record_id] = index
        errors += [f"{prefix}: {error}" for error in validate_record(record, app=spec)]
    return errors


def _error_body(error: HTTPError, limit: int = 500) -> str:
    try:
        body = error.read().decode("utf-8", errors="replace").strip()
    except OSError:
        return "(no response body)"
    if len(body) > limit:
        body = body[:limit].rstrip() + "..."
    return body or "(empty response body)"


def request_teacher(prompt: str, base_url: str, model: str, api_key: str) -> str:
    """Call an OpenAI-compatible chat completions endpoint and return the assistant text."""
    url = base_url.rstrip("/") + "/chat/completions"
    body = {"model": model, "messages": [{"role": "user", "content": prompt}]}
    http_request = Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urlopen(http_request, timeout=120) as response:
            payload = json.loads(response.read().decode("utf-8"))
    except HTTPError as error:
        raise ValueError(f"HTTP {error.code} {error.reason}: {_error_body(error)}") from error
    try:
        content = payload["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("teacher response is missing choices[0].message.content") from error
    if not isinstance(content, str):
        raise TypeError("teacher response content must be a string")
    return content


def __getattr__(name: str) -> object:
    if name == "APP_NAMES":  # read live: apps registered after import still appear
        return registry.APP_NAMES
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="musdk teacher", description="Generate and validate teacher request data for an app.")
    parser.add_argument("--app", choices=registry.APP_NAMES, default="todo", help="app to generate data for")
    actions = parser.add_mutually_exclusive_group(required=True)
    actions.add_argument("--print-prompt", action="store_true", help="print the teacher prompt")
    actions.add_argument("--validate", type=Path, metavar="PATH", help="validate a labelled JSON dataset")
    actions.add_argument("--generate", action="store_true", help="request labelled data from a teacher endpoint")
    parser.add_argument("--count", type=int, default=20, help="number of requests to ask for")
    parser.add_argument("--out", type=Path, help="output path for --generate")
    parser.add_argument("--base-url", help="OpenAI-compatible API base URL for --generate")
    parser.add_argument("--model", help="teacher model name for --generate")
    args = parser.parse_args(argv)
    if args.count < 1:
        parser.error("--count must be at least 1")
    spec = get_app(args.app)
    if args.print_prompt:
        print(build_prompt(args.count, spec))
        return 0
    if args.validate is not None:
        return _run_validate(args.validate, spec)
    return _run_generate(args, parser, spec)


def _run_validate(path: Path, spec: AppSpec) -> int:
    try:
        with ensure_not_heldout(path).open(encoding="utf-8") as file:
            dataset = json.load(file)
    except (OSError, ValueError) as error:
        print(f"error: cannot read {path}: {error}", file=sys.stderr)
        return 1
    errors = validate_records(dataset, app=spec)
    for error in errors:
        print(error, file=sys.stderr)
    if errors:
        return 1
    print(f"Valid: {len(dataset['requests'])} requests")
    return 0


def _run_generate(args: argparse.Namespace, parser: argparse.ArgumentParser, spec: AppSpec) -> int:
    missing = [
        flag for flag, value in (("--out", args.out), ("--base-url", args.base_url), ("--model", args.model))
        if not value
    ]
    if missing:
        parser.error("--generate requires " + ", ".join(missing))
    try:
        out = ensure_not_heldout(args.out)
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 1
    api_key = os.environ.get("TEACHER_API_KEY")
    if not api_key:
        print("error: TEACHER_API_KEY is not set", file=sys.stderr)
        return 1
    try:
        content = request_teacher(build_prompt(args.count, spec), args.base_url, args.model, api_key)
    except (OSError, ValueError, TypeError) as error:
        print(f"error: teacher request failed: {error}", file=sys.stderr)
        return 1
    problems = _generate_problems(content, args.count, spec)
    if problems:
        raw_path = _save_raw_reply(out, content)
        for problem in problems:
            print(problem, file=sys.stderr)
        print(f"error: teacher reply rejected; raw reply saved to {raw_path}", file=sys.stderr)
        return 1
    requests = parse_response(content, spec)
    dataset = {"reference_date": REFERENCE_DATE.isoformat(), "requests": requests}
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as file:
        json.dump(dataset, file, indent=2)
        file.write("\n")
    print(f"Wrote {len(requests)} requests to {out}")
    return 0


def _generate_problems(content: str, count: int, spec: AppSpec) -> list[str]:
    """Every reason a teacher reply cannot be written as a dataset, empty when it can."""
    try:
        requests, payload = _extract_payload(content)
    except ValueError as error:
        return [f"error: teacher request failed: {error}"]
    expected_date = REFERENCE_DATE.isoformat()
    if isinstance(payload, dict) and payload.get("reference_date", expected_date) != expected_date:
        return [f"error: teacher reference_date {payload['reference_date']!r} is not {expected_date!r}"]
    if len(requests) != count:
        return [f"error: teacher returned {len(requests)} requests, expected {count}"]
    return validate_records({"reference_date": REFERENCE_DATE.isoformat(), "requests": requests}, app=spec)


def _save_raw_reply(out: Path, content: str) -> Path:
    raw_path = out.with_name(out.name + ".raw.txt")
    raw_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path.write_text(content, encoding="utf-8")
    return raw_path


if __name__ == "__main__":
    raise SystemExit(main())
