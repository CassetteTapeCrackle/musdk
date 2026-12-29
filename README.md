# MuSDK™

MuSDK™ puts a tiny language model behind any app. You describe the app once as a typed contract (its
state, its tools and their arguments). A small model answers closed questions about a request with
calibrated probabilities, plain Python code runs the loop and executes the tools, and a lean
reasoning layer handles the cases where the model is unsure. The agent asks when it is unsure and
declines what the app cannot do.

Status: alpha (`0.1.0a2`). The command line, the app contract and the pipeline work. The example model archives are served from the `v0.1.0a1` GitHub Release (see [docs/models.md](docs/models.md)).

## Install

The PyPI distribution is named `musdk-ai`; the import package and the command are `musdk`. From a
checkout, build the wheel with `uv build` and install it (`pip install dist/musdk_ai-*.whl`), or use
`uv sync` and `uv run musdk ...`. The commands below assume it is installed.

    pip install musdk-ai                  # contract, runtime, CLI, lexical baseline (no dependencies)
    pip install "musdk-ai[model]"         # run ONNX model artifacts (numpy, onnxruntime, tokenizers)
    pip install "musdk-ai[demo]"          # the local chat demo (gradio)
    pip install "musdk-ai[onnx]"          # build ONNX artifacts from a checkpoint (torch, transformers, onnx)

Python 3.11 or newer. With uv from a checkout: `uv sync --extra model` then `uv run musdk ...`.

## Quickstart

    musdk --version
    musdk apps                         # registered apps, their tools and risks, and the backends
    musdk doctor                       # Python, extras, bundled resources
    musdk resources                    # where the bundled datasets, configs and examples live

    DATA="$(musdk resources data)"
    musdk check --app todo --file "$DATA/todo/dev/requests.json" --lexical
    musdk eval  --app table --file "$DATA/table/requests.json" --backend lexical
    musdk serve --lexical              # local chat demo, needs the demo extra

`check` validates a labelled dataset against the app contract and replays it with a perfect oracle.
`eval` runs a decision backend on it. The lexical backend is a word-overlap baseline that needs no
model, so everything above runs on a fresh install.

## Commands

| Command | What it does |
| --- | --- |
| `apps`, `doctor`, `resources`, `models` | Inspect the install, bundled files and downloadable models |
| `check`, `eval`, `calibrate` | Validate a dataset, run a backend on it, fit temperatures and risk thresholds |
| `teacher`, `export`, `known-cases` | Prompt a teacher model for training requests, export decision examples, build a known-case store |
| `build-onnx`, `gate` | Build an int8 ONNX artifact, compare a candidate report with the champion |
| `pipeline` | Run a whole JSON recipe (check, export, mix, rows, train, calibrate, eval, gate, build-onnx) with provenance |
| `serve` | Local chat demo with ask and confirm turns and session persistence |

Every command has `--help`. The full workflow is in [docs/sdk-guide.md](docs/sdk-guide.md).

## Your own app

An app is a connector module that registers itself. The bundled notes example is a complete one:

    MUSDK_APPS=musdk.examples.notes_app.app \
      musdk check --app notes --file "$(musdk resources examples)/notes_app/data/requests.json" --lexical

For your own app, write a module that calls `register_app(spec)`, put it on `PYTHONPATH` and name it
in `MUSDK_APPS` (comma separated), or declare a `musdk.apps` entry point in your package.
The contract is described in [docs/sdk-guide.md](docs/sdk-guide.md) and
[docs/architecture.md](docs/architecture.md).

## Models

Model artifacts are not part of the wheel. `musdk models list` shows what the manifest knows,
`musdk models fetch NAME` installs one into your user cache after verifying its checksums, and
`musdk doctor --model NAME --verify` checks it again. Details and licenses: [docs/models.md](docs/models.md). Runnable examples ship in `musdk resources examples` (`README.md` there).

## Documentation

- [docs/sdk-guide.md](docs/sdk-guide.md): contract, commands, recipes, gates.
- [docs/architecture.md](docs/architecture.md): how the pieces fit.
- [docs/fine-tuning-guide.md](docs/fine-tuning-guide.md): from teacher data to a calibrated model.
- [docs/onnx-runtime.md](docs/onnx-runtime.md): the lean CPU runtime and building artifacts.
- [docs/models.md](docs/models.md): model manifest, cache and licenses.
- [docs/table-app.md](docs/table-app.md): the second built-in app.
- [agent_instructions/](agent_instructions/README.md): role playbooks for coding agents working on a MuSDK app.
- [CONTRIBUTING.md](CONTRIBUTING.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md).

## Project

Source and issues: https://github.com/CassetteTapeCrackle/musdk (maintainer: [@CassetteTapeCrackle](https://github.com/CassetteTapeCrackle)).

## License

The MuSDK code is released under the GNU Affero General Public License v3.0 only
([LICENSE](LICENSE)). Commercial licensing is available on request: open an issue at
https://github.com/CassetteTapeCrackle/musdk/issues or contact [@CassetteTapeCrackle](https://github.com/CassetteTapeCrackle). Model weights are separate and
keep their own licenses (Crivo is CC-BY-NC-4.0, Laya's base is Apache-2.0): see [NOTICE](NOTICE).
