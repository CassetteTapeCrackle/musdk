# Changelog

All notable changes to MuSDK™ are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project follows
[Semantic Versioning](https://semver.org/) once it leaves alpha.

## [Unreleased]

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
