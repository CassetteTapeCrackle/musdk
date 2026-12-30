# MuSDK™

MuSDK™ puts a tiny language model behind any app. You describe the app once as a typed contract (its
state, its tools and their arguments). A small model answers closed questions about a request with
calibrated probabilities, plain Python code runs the loop and executes the tools, and a lean
reasoning layer handles the cases where the model is unsure. The agent asks when it is unsure and
declines what the app cannot do.

Status: alpha (`0.1.0a2`). The command line, the app contract and the pipeline work. Four ONNX
model archives are published on GitHub Releases: two general base starter models on `v0.1.0a2`
(`laya-base-onnx-int8`, `crivo-68m-base-onnx-int8`) and two `todo`-only example fine-tunes on
`v0.1.0a1` (see [docs/models.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/models.md)).

## Install

The PyPI distribution is named `musdk-ai`; the import package and the command are `musdk`. From a
checkout, build the wheel with `uv build` and install it (`pip install dist/musdk_ai-*.whl`), or use
`uv sync` and `uv run musdk ...`. The commands below assume it is installed.

    pip install musdk-ai                  # contract, runtime, CLI, lexical baseline (no dependencies)
    pip install "musdk-ai[model]"         # run ONNX model artifacts (numpy, onnxruntime, tokenizers)
    pip install "musdk-ai[demo]"          # the local chat demo (gradio)
    pip install "musdk-ai[laya]"          # the PyTorch Laya backend (laya, torch, transformers)
    pip install "musdk-ai[gliner2]"       # the GLiNER2 backend
    pip install "musdk-ai[onnx]"          # build ONNX artifacts from a checkpoint (torch, transformers, onnx)
    pip install "musdk-ai[train]"         # fine-tune and build: laya, torch, transformers, huggingface-hub, onnx

Python 3.11 or newer. With uv from a checkout: `uv sync --extra model` then `uv run musdk ...`.
Fine-tuning a Laya or Crivo model needs `[train]` and a base model from Hugging Face
(`convaiinnovations/laya` or `tardellirs/crivo-68m`); the guide shows the download.

## Quickstart

    musdk --version
    musdk apps                         # registered apps, their tools and risks, and the backends
    musdk doctor                       # Python, which optional packages import, bundled resources
    musdk resources                    # where the bundled datasets, configs and examples live

    musdk check --lexical              # the to-do app's bundled dev and stress sets
    musdk eval  table --backend lexical
    musdk serve --lexical              # local chat demo, needs the demo extra
    musdk serve table                  # another app: pass its name
    musdk ui                           # desktop demo window, or: musdk ui table --browser
    musdk pipeline todo-smoke          # a bundled recipe by name

`check` validates a labelled dataset against the app contract and replays it with a perfect oracle.
`eval` runs a decision backend on it. The lexical backend is a word-overlap baseline that needs no
model, so everything above except `serve` and `ui` runs on a fresh install. `doctor` exits 1 if a
bundled resource or checked model is broken, and lists optional packages as `yes` or `no`.

Commands default to the `todo` app and take the app as a positional name (`musdk eval table`) or as
`--app table`. `--file` takes a path or a bundled split name (`dev`, `stress`), and `--model` takes a
manifest alias (`laya`, `laya-v2`, `crivo-base`). The explicit forms still work:
`musdk check --app todo --file "$(musdk resources data)/todo/dev/requests.json"`.

## Commands

| Command | What it does |
| --- | --- |
| `apps`, `doctor`, `resources`, `models` | Inspect the install, bundled files and downloadable models |
| `check`, `eval`, `calibrate` | Validate a dataset, run a backend on it, fit temperatures and risk thresholds |
| `teacher`, `export`, `known-cases` | Prompt a teacher model for training requests, export decision examples, build a known-case store |
| `build-onnx`, `gate` | Build an int8 ONNX artifact, compare a candidate report with the champion |
| `pipeline` | Run a whole JSON recipe (check, export, mix, rows, train, calibrate, eval, gate, build-onnx) with provenance |
| `serve`, `ui` | Local chat demo (Gradio) and checkout desktop/browser demo with ask and confirm turns |

Every command has `--help`. The full workflow is in [docs/sdk-guide.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/sdk-guide.md).

## Your own app

An app is a connector module that registers itself. The bundled notes example is a complete one:

    MUSDK_APPS=musdk.examples.notes_app.app \
      musdk check --app notes --file "$(musdk resources examples)/notes_app/data/requests.json" --lexical

For your own app, write a module that calls `register_app(spec)`, put it on `PYTHONPATH` and name it
in `MUSDK_APPS` (comma separated), or declare a `musdk.apps` entry point in your package.
The contract is described in [docs/sdk-guide.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/sdk-guide.md) and
[docs/architecture.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/architecture.md).

## Embed it in a Python app

The agent is a Python library as well as a command line. Wire it behind your own program like this:

    from musdk import Agent, ReasoningAgent, Settings, CalibratedBackend, build_backend

`Agent` and `ReasoningAgent` take a request and your app state and return the calls to make.
`musdk.runtime.chat` adds ask and confirm turns, and `musdk.runtime.session_store` saves a chat to
JSON. Two rules matter. `app.run` must be pure (no database, API or file writes), because the
reasoning layer runs it speculatively, and the state must be `copy.deepcopy`-able with a
JSON-serializable `snapshot`. You commit the returned calls to your real database yourself. A working
SQLite example, forcing confirmation on deletes, and a sidecar for non-Python apps are in
[Step 4 of the SDK guide](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/sdk-guide.md#11-step-4-embed-the-agent-in-a-python-app). Limits: at most 63
tools and 63 options per item kind, Laya reads 512 tokens, arguments are `text`, `date` or an item kind,
and read-only questions need a `query_hook` you write.

## Models

Model artifacts are not part of the wheel. `musdk models list` shows what the manifest knows,
`musdk models fetch NAME` installs one into your user cache after verifying its checksums, and
`musdk doctor --model NAME --verify` checks it again. `NAME` is the full name or a short alias, for
example `musdk models fetch laya-v2` or `musdk models fetch crivo-base`. Four models are published:

- **General base starters (`v0.1.0a2`):** `laya-base-onnx-int8` (Apache-2.0) and
  `crivo-68m-base-onnx-int8` (CC-BY-NC-4.0), un-fine-tuned ONNX starters for trying Tier 1 or
  Tier 2 calibration on any new app without PyTorch.
- **To-do example fine-tunes (`v0.1.0a1`):** `laya-v2-pruned2-onnx-int8` and
  `crivo-68m-v2-onnx-int8` (and their `v2` calibration configs), fine-tuned for the `todo` app only.

For Tier 3 (app-specific fine-tuning), fine-tune a base model from Hugging Face (`convaiinnovations/laya`,
`tardellirs/crivo-68m`) with the bundled trainers (`finetune_laya.py`, `finetune_crivo.py`) and build
your own artifact. A third ONNX backend, `bekko`, runs a Bekko model folder. Details and licenses: [docs/models.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/models.md). Runnable examples ship in `musdk resources examples` (`README.md` there).

## Documentation

- [docs/sdk-guide.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/sdk-guide.md): contract, commands, recipes, gates, and Step 4, embedding in a Python app.
- [docs/architecture.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/architecture.md): how the pieces fit.
- [docs/fine-tuning-guide.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/fine-tuning-guide.md): from teacher data to a calibrated model.
- [docs/onnx-runtime.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/onnx-runtime.md): the lean CPU runtime and building artifacts.
- [docs/models.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/models.md): model manifest, cache and licenses.
- [docs/table-app.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/table-app.md): the second built-in app.
- [agent_instructions/](https://github.com/CassetteTapeCrackle/musdk/blob/main/agent_instructions/README.md): role playbooks for coding agents working on a MuSDK app.
- [CONTRIBUTING.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/CONTRIBUTING.md), [SECURITY.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/SECURITY.md), [CHANGELOG.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/CHANGELOG.md).

## Project

Source and issues: https://github.com/CassetteTapeCrackle/musdk (maintainer: [@CassetteTapeCrackle](https://github.com/CassetteTapeCrackle)).

## License

The MuSDK code is released under the GNU Affero General Public License v3.0 only
([LICENSE](https://github.com/CassetteTapeCrackle/musdk/blob/main/LICENSE)). Commercial licensing is available on request: open an issue at
https://github.com/CassetteTapeCrackle/musdk/issues or contact [@CassetteTapeCrackle](https://github.com/CassetteTapeCrackle). Model weights are separate and
keep their own licenses (Crivo is CC-BY-NC-4.0 and needs attribution to `tardellirs`, Laya's base is Apache-2.0): see [NOTICE](https://github.com/CassetteTapeCrackle/musdk/blob/main/NOTICE).
