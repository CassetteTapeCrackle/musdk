"""Save and load a chat session as JSON, so a conversation survives a restart.

The file stores the app state snapshot plus the pending call, missing arguments and resume context
needed by chat.Session. Writes are atomic: the JSON goes to a temp file in the same folder, then replaces
the target. Version and schema are checked on load and bad files fail with SessionStoreError.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from collections.abc import Mapping
from datetime import date
from pathlib import Path

from musdk.contract.registry import AppSpec
from musdk.contract.schema import Arg, arg_value_type
from musdk.runtime.agent import Call
from musdk.runtime.chat import Session

VERSION = 1


class SessionStoreError(ValueError):
    """The session file cannot be read, decoded, or written as a valid session."""


def save_session(path: Path | str, session: Session, app_name: str) -> None:
    """Write the session to path atomically, replacing any previous file."""
    path = Path(path)
    payload = {
        "version": VERSION,
        "app": app_name,
        "state": session.state.snapshot(),
        "pending": _encode_call(session.pending) if session.pending is not None else None,
        "missing": list(session.missing),
        "request": session.request,
        "today": session.today.isoformat() if session.today is not None else None,
        "resume": session.resume,
        "completed": [_encode_call(call) for call in session.completed],
    }
    try:
        text = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    except (TypeError, ValueError) as error:
        raise SessionStoreError(f"cannot encode session for {path}: {error}") from error
    _write_atomic(path, text)


def load_session(path: Path | str, app_spec: AppSpec) -> Session:
    """Read a session written by save_session for app_spec."""
    path = Path(path)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise FileNotFoundError(f"session file not found: {path}") from None
    except OSError as error:
        raise SessionStoreError(f"cannot read session file {path}: {error}") from error
    try:
        payload = json.loads(text)
    except (json.JSONDecodeError, UnicodeDecodeError) as error:
        raise SessionStoreError(f"session file {path} is not valid JSON: {error}") from error
    if not isinstance(payload, Mapping):
        raise SessionStoreError(f"session file {path} must contain a JSON object")
    return _decode_session(payload, app_spec, path)


def _encode_call(call: Call) -> dict[str, object]:
    return {
        "tool": call.tool,
        "args": {name: _encode_value(value) for name, value in call.args.items()},
        "confidence": call.confidence,
    }


def _encode_value(value: object) -> object:
    return value.isoformat() if isinstance(value, date) else value


def _write_atomic(path: Path, text: str) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        descriptor, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    except OSError as error:
        raise SessionStoreError(f"cannot save session to {path}: {error}") from error
    temp_path = Path(temp_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_path, path)
    except OSError as error:
        temp_path.unlink(missing_ok=True)
        raise SessionStoreError(f"cannot save session to {path}: {error}") from error


def _decode_session(payload: Mapping[str, object], app_spec: AppSpec, path: Path) -> Session:
    version = _required_field(payload, "version", path)
    if isinstance(version, bool) or version != VERSION:
        raise SessionStoreError(
            f"session file {path} has unsupported version {version!r}; expected {VERSION}"
        )
    app_name = _required_field(payload, "app", path)
    if app_name != app_spec.name:
        raise SessionStoreError(
            f"session file {path} is for app {app_name!r}, expected {app_spec.name!r}"
        )
    state = _decode_state(_required_field(payload, "state", path), app_spec, path)
    pending_raw = _required_field(payload, "pending", path)
    pending = None if pending_raw is None else _decode_call(pending_raw, app_spec, path, "pending")
    missing = _decode_missing(_required_field(payload, "missing", path), pending, app_spec, path)
    request = _required_field(payload, "request", path)
    if not isinstance(request, str):
        raise SessionStoreError(f"session file {path}: request must be a string")
    today = _decode_today(_required_field(payload, "today", path), path)
    resume = _required_field(payload, "resume", path)
    if not isinstance(resume, bool):
        raise SessionStoreError(f"session file {path}: resume must be a boolean")
    completed_raw = _required_field(payload, "completed", path)
    if not isinstance(completed_raw, list):
        raise SessionStoreError(f"session file {path}: completed must be a list")
    completed = tuple(
        _decode_call(item, app_spec, path, f"completed[{index}]")
        for index, item in enumerate(completed_raw)
    )
    return Session(
        state=state,
        pending=pending,
        missing=missing,
        request=request,
        today=today,
        resume=resume,
        completed=completed,
    )


def _required_field(payload: Mapping[str, object], key: str, path: Path) -> object:
    if key not in payload:
        raise SessionStoreError(f"session file {path} is missing field {key!r}")
    return payload[key]


def _decode_state(raw: object, app_spec: AppSpec, path: Path) -> object:
    if not isinstance(raw, Mapping):
        raise SessionStoreError(f"session file {path}: state must be an object")
    try:
        return app_spec.state_from_snapshot(raw)
    except (ValueError, TypeError, KeyError) as error:
        raise SessionStoreError(f"session file {path} has invalid app state: {error}") from error


def _decode_call(raw: object, app_spec: AppSpec, path: Path, label: str) -> Call:
    if not isinstance(raw, Mapping):
        raise SessionStoreError(f"session file {path}: {label} must be an object")
    tool_name = raw.get("tool")
    if not isinstance(tool_name, str) or tool_name not in app_spec.tools_by_name:
        raise SessionStoreError(
            f"session file {path}: {label} has unknown tool {tool_name!r} for app {app_spec.name!r}"
        )
    tool = app_spec.tools_by_name[tool_name]
    raw_args = raw.get("args")
    if not isinstance(raw_args, Mapping):
        raise SessionStoreError(f"session file {path}: {label} args must be an object")
    args_by_name = {arg.name: arg for arg in tool.args}
    unknown = set(raw_args) - set(args_by_name)
    if unknown:
        raise SessionStoreError(
            f"session file {path}: {label} tool {tool_name!r} has unknown arguments {sorted(unknown)}"
        )
    args = {
        name: _decode_arg(app_spec, args_by_name[name], value, path, f"{label}.args.{name}")
        for name, value in raw_args.items()
    }
    confidence = raw.get("confidence")
    if isinstance(confidence, bool) or not isinstance(confidence, (int, float)):
        raise SessionStoreError(f"session file {path}: {label} has invalid confidence {confidence!r}")
    if not math.isfinite(confidence):
        raise SessionStoreError(f"session file {path}: {label} has invalid confidence {confidence!r}")
    return Call(tool_name, args, float(confidence))


def _decode_arg(app_spec: AppSpec, arg: Arg, raw: object, path: Path, label: str) -> object:
    if raw is None:
        if arg.is_required:
            raise SessionStoreError(f"session file {path}: {label} must not be null")
        return None
    value_type = arg_value_type(app_spec.app, arg)
    if value_type == "date":
        if not isinstance(raw, str):
            raise SessionStoreError(f"session file {path}: {label} must be an ISO date")
        try:
            return date.fromisoformat(raw)
        except ValueError:
            raise SessionStoreError(f"session file {path}: {label} is not an ISO date: {raw!r}") from None
    if value_type == "int":
        if not isinstance(raw, int) or isinstance(raw, bool):
            raise SessionStoreError(f"session file {path}: {label} must be an integer")
        return raw
    if not isinstance(raw, str):
        raise SessionStoreError(f"session file {path}: {label} must be a string")
    return raw


def _decode_missing(raw: object, pending: Call | None, app_spec: AppSpec, path: Path) -> tuple[str, ...]:
    if not isinstance(raw, list) or not all(isinstance(name, str) for name in raw):
        raise SessionStoreError(f"session file {path}: missing must be a list of strings")
    missing = tuple(raw)
    if len(set(missing)) != len(missing):
        raise SessionStoreError(f"session file {path}: missing has duplicate arguments")
    if missing and pending is None:
        raise SessionStoreError(f"session file {path}: missing arguments need a pending call")
    if pending is not None:
        tool = app_spec.tools_by_name[pending.tool]
        arg_names = {arg.name for arg in tool.args}
        unknown = [name for name in missing if name not in arg_names]
        if unknown:
            raise SessionStoreError(
                f"session file {path}: missing names unknown arguments {unknown} for {pending.tool!r}"
            )
    return missing


def _decode_today(raw: object, path: Path) -> date | None:
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise SessionStoreError(f"session file {path}: today must be an ISO date or null")
    try:
        return date.fromisoformat(raw)
    except ValueError:
        raise SessionStoreError(f"session file {path}: today is not an ISO date: {raw!r}") from None
