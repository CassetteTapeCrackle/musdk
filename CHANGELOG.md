# Changelog

All notable changes to MuSDK™ are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
[Semantic Versioning](https://semver.org/) once it leaves alpha.

## [Unreleased]

## [0.1.0a3]

### Added

- Top-level public Python API (`musdk/__init__.py`) and PEP 561 `py.typed` marker.
- Bundled PyTorch Crivo trainer (`musdk.tools.finetune_crivo`) wired into the `crivo` model adapter.
- Published general base ONNX starter models on `v0.1.0a2` (`laya-base-onnx-int8`, `crivo-68m-base-onnx-int8`) with explicit `app` scope in `manifest.json` and short CLI aliases (`laya-base`, `crivo-base`, `laya-v2`, `crivo-v2`).
- Native desktop demo apps (`musdk ui`, `ui/todo_app.py`, `ui/table_app.py`) with live RSS/latency telemetry and reusable zero-dependency Liquid Glass UI components (`ui/src/musdkWidget.js`, `ui/src/liquidGlass.js`, `ui/src/jellyBody.js`, `ui/components.html`).
- Streamlined CLI defaults and shortcuts across `check`, `eval`, `calibrate`, `serve`, `ui`, `models`, and `pipeline`, plus runnable `python -m musdk.eval`.
- Optional extras `laya`, `gliner2`, `train`, and `desktop` in `pyproject.toml`, and `licenses/Apache-2.0.txt` in wheel/sdist distributions.
- Step 4 Python runtime embedding guide in `docs/sdk-guide.md` and visual README/UI showcase assets under `assets/`.

### Fixed

- Hardened runtime safety, contract validation (`value_type`, arg kinds, `<= 63` tools), `candidates.py` (unquoted numbers, apostrophe quotes, Unicode), `dates.py` (month-prefix false positives, `YYYY/MM/DD`, `last friday`), and reasoning queue/pronoun handling.
- Fixed `chat.confirm` double-executing resumed calls, reloaded session confirmation, `session_store.save_session` using `App.snapshot(state)`, `musdk serve` `--host`/`--port` forwarding, `build-onnx` weight-file append on rebuild, `promotion_gate` latency summary comparison, and resolved-path `heldout` guards across CLI and library entry points.

## [0.1.0a2]

### Fixed

- Chat no longer loops on a missing-value question when the next message is a new request; an unread answer now drops the pending question and runs the message as a new request.
- Typing `cancel`, `never mind`, `forget it`, `stop`, `abort` or `quit` clears a pending question or confirmation.
- Ambiguous answers still ask again instead of guessing.

## [0.1.0a1]

First public alpha.

### Added

- The `musdk-ai` distribution (import package and command: `musdk`), source in `src/musdk`: `contract`, `runtime`, `apps`, `backends`, `models`,
  `pipeline`, `eval` and `tools`, with the `musdk` command.
- Commands: `apps`, `doctor`, `resources`, `models`, `check`, `eval`, `calibrate`, `teacher`,
  `export`, `known-cases`, `build-onnx`, `gate`, `serve` and `pipeline`.
- Built-in `todo` and `table` apps, the `notes` example and plugin loading for apps, backends and
  model families.
- Backends: lexical baseline, Laya and Crivo (PyTorch and ONNX Runtime), Bekko ONNX and others.
- Model manifest, user cache and checksum verification (`musdk models list|fetch|path`).
- Bundled datasets, calibration configs, a smoke recipe and known-case samples, reachable through
  `musdk resources`.
- Extras: `model` (ONNX Runtime backends), `onnx` (artifact builds) and `demo` (chat demo).
- A wheel install test that runs the CLI from a clean virtual environment.
- Plugin environment variables `MUSDK_APPS`, `MUSDK_BACKENDS` and `MUSDK_MODELS`.
- A reserved `ui/` folder for the later interface.
- AGPL-3.0-only license for all MuSDK code, data and configs, with commercial licensing available on request.
