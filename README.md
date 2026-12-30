<p align="center">
  <img src="https://raw.githubusercontent.com/CassetteTapeCrackle/musdk/main/assets/readme-header.png" alt="MuSDK - Build a tiny local agent for your own app" width="100%">
</p>

<p align="center">
  <a href="https://github.com/CassetteTapeCrackle/musdk/actions/workflows/tests.yml"><img src="https://github.com/CassetteTapeCrackle/musdk/actions/workflows/tests.yml/badge.svg?branch=main" alt="CI"></a>
  <a href="https://pypi.org/project/musdk-ai/"><img src="https://img.shields.io/pypi/v/musdk-ai?color=111111" alt="PyPI version"></a>
  <a href="https://pypi.org/project/musdk-ai/"><img src="https://img.shields.io/pypi/pyversions/musdk-ai?color=111111" alt="Python versions"></a>
  <a href="https://github.com/CassetteTapeCrackle/musdk/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-AGPL--3.0-111111" alt="License AGPL-3.0"></a>
  <a href="https://musdk.dev"><img src="https://img.shields.io/badge/website-musdk.dev-111111" alt="musdk.dev"></a>
</p>

MuSDK puts a tiny local language model behind any app. Describe your app once as a typed contract
(its state, tools, arguments, and risk levels). A small weight-only int8 ONNX model answers closed
questions from your live state with calibrated probabilities on CPU, while plain Python code runs
the loop, asks before risky edits, and declines what the app cannot do.

## Why MuSDK

- **Runs locally on CPU.** Weight-only int8 ONNX Runtime inference needs zero PyTorch, zero GPU,
  and zero cloud API bills at runtime.
- **Bounded to your real schema.** Every request compiles into closed questions drawn from your
  app's live tools and items, so the model picks valid actions and existing records.
- **Calibrated risk gates.** Safe additions run directly, low-confidence or destructive actions
  pause for user confirmation, and unsupported requests are declined cleanly.
- **One pipeline from contract to artifact.** Validate datasets, generate teacher data, fine-tune
  Laya or Crivo, calibrate thresholds, run promotion gates, and build verified int8 ONNX artifacts.
- **Drop-in Liquid Glass UI.** Zero-dependency ES modules provide a jelly pill, a frosted chat box,
  and a Confirm / Cancel risk gate ready to mount over light or dark apps.

## Quickstart

Python 3.11 or newer. The PyPI distribution is `musdk-ai`; the import package and CLI are `musdk`.

```sh
pip install "musdk-ai[model]"

musdk models fetch crivo-base      # general ONNX starter (or laya-base, Apache-2.0)
musdk check                        # validate the built-in to-do contract and dev dataset
musdk eval table --backend lexical # evaluate the table app with zero model weights
musdk serve                        # launch the local Gradio chat demo (needs [demo])
```

From a source checkout with `uv`:

```sh
uv sync --extra model --extra desktop
uv run musdk ui                    # native desktop demo with Liquid Glass UI and live stats
uv run musdk ui table --browser    # open the table demo in a browser tab (needs no pywebview)
```

## Install extras

| Extra | Command | Includes |
| --- | --- | --- |
| Core | `pip install musdk-ai` | Contract, runtime, CLI, lexical baseline (zero dependencies) |
| `model` | `pip install "musdk-ai[model]"` | Lean CPU ONNX Runtime backends (`numpy`, `onnxruntime`, `tokenizers`) |
| `demo` | `pip install "musdk-ai[demo]"` | Local Gradio chat demo (`musdk serve`) |
| `desktop` | `pip install "musdk-ai[desktop]"` | Native desktop demo windows (`musdk ui`, `pywebview`) |
| `laya` | `pip install "musdk-ai[laya]"` | PyTorch Laya backend and trainer (`laya`, `torch`, `transformers`) |
| `train` | `pip install "musdk-ai[train]"` | End-to-end Laya and Crivo fine-tuning plus ONNX artifact builds |

## Embed in your Python app

Define a pure connector module with `App`, `Tool`, `Arg`, and `AppSpec`, register it with
`register_app(spec)` (via `MUSDK_APPS` or a `musdk.apps` entry point), and call the runtime directly:

```python
from datetime import date
from musdk import Agent, ReasoningAgent, Settings, build_backend, get_app

spec = get_app("todo")
backend = build_backend("crivo-onnx", "/path/to/model")
agent = ReasoningAgent(Agent(spec.app, backend, Settings(act_at={"delete": 1.01})), app=spec.app)

result = agent.run("add buy milk due Friday", spec.starting_state, date.today())
# Commit result.calls to your database or store; keep app.run pure for speculative checks.
```

`musdk.runtime.chat` adds multi-turn ask, confirm, and cancel turns (`Session.last_applied` lists
every committed call), and `musdk.runtime.session_store` persists sessions to JSON. See the full
walkthrough (including a SQLite pattern and a non-Python sidecar setup) in
[Step 4 of the SDK guide](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/sdk-guide.md#11-step-4-embed-the-agent-in-a-python-app).

## Drop-in Liquid Glass UI

The [ui/](https://github.com/CassetteTapeCrackle/musdk/blob/main/ui/README.md) folder ships
dependency-free ES modules (`ui/src/musdkWidget.js`, `ui/src/musdkWidget.css`,
`ui/src/liquidGlass.js`, `ui/src/jellyBody.js`) with a WebGL2 refraction engine and automatic CSS
fallback. Both **Clear Liquid Glass** and **Plain White Liquid Glass** finishes work over light and
dark surfaces, with a built-in Confirm / Cancel risk gate.

<p align="center">
  <img src="https://raw.githubusercontent.com/CassetteTapeCrackle/musdk/main/assets/ui-components.png" alt="MuSDK Liquid Glass UI components on warm paper and darkroom surfaces" width="100%">
</p>

```js
import { createMuSDKWidget } from "./src/musdkWidget.js";

const widget = createMuSDKWidget(document.getElementById("app"), {
  finish: "clear",       // "clear" or "white"
  surfaceTone: "light",  // "light" or "dark"
  onSend: (text) => sendToAgent(text),
  onConfirm: () => confirmPendingCall(),
  onCancel: () => cancelPendingCall(),
});
```

Run `musdk ui` (or `uv run python ui/app.py --browser`) from a checkout to try the full interactive
desktop demo with live RSS memory, request latency, and closed-question traces, or open
`/components.html` to test every widget finish side by side:

<p align="center">
  <img src="https://raw.githubusercontent.com/CassetteTapeCrackle/musdk/main/assets/ui-demo.png" alt="MuSDK desktop demo app with Liquid Glass widget and live telemetry" width="100%">
</p>

## Published ONNX models

Model weights stay out of the wheel and download on demand with full sha256 verification into
`~/.cache/musdk/models/`.

| Model | Alias | Size | License | Intended use |
| --- | --- | --- | --- | --- |
| `laya-base-onnx-int8` | `laya-base` | 440 MiB | Apache-2.0 | General starter for any new app (calibrate on your dev set) |
| `crivo-68m-base-onnx-int8` | `crivo-base` | 136 MiB | CC-BY-NC-4.0 | Lightweight general starter for any new app |
| `laya-v2-pruned2-onnx-int8` | `laya-v2` | 417 MiB | Apache-2.0 | Fine-tuned example for the built-in `todo` app |
| `crivo-68m-v2-onnx-int8` | `crivo-v2` | 136 MiB | CC-BY-NC-4.0 | Fine-tuned example for the built-in `todo` app |

For app-specific fine-tuning, both Laya (`convaiinnovations/laya`) and Crivo
(`tardellirs/crivo-68m`) have bundled trainers (`finetune_laya.py`, `finetune_crivo.py`) and ONNX
builders (`musdk build-onnx`). See [docs/models.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/models.md)
and [docs/fine-tuning-guide.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/fine-tuning-guide.md).

## CLI overview

| Command | Purpose |
| --- | --- |
| `apps`, `doctor`, `resources`, `models` | Inspect apps, environment health, bundled files, and ONNX models |
| `check`, `eval`, `calibrate` | Validate contracts and datasets, evaluate backends, fit temperatures and risk gates |
| `teacher`, `export`, `known-cases` | Generate and validate teacher batches, export decision examples, build known-case caches |
| `build-onnx`, `gate`, `pipeline` | Build verified int8 ONNX artifacts, enforce promotion gates, run JSON recipes with provenance |
| `serve`, `ui` | Launch the Gradio chat demo or the Liquid Glass desktop demo |

Every command supports `--help`.

## Documentation

- [docs/sdk-guide.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/sdk-guide.md): contract, CLI reference, recipes, gates, and Step 4 Python embedding.
- [docs/architecture.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/architecture.md): how the loop, compiler, backends, and reasoning layer fit together.
- [docs/fine-tuning-guide.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/fine-tuning-guide.md): teacher data, mixes, Laya and Crivo fine-tuning, and calibration.
- [docs/onnx-runtime.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/onnx-runtime.md): lean CPU runtime and int8 ONNX artifact builds.
- [docs/models.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/docs/models.md): model manifest, cache verification, and weight licenses.
- [ui/README.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/ui/README.md): desktop demos and reusable Liquid Glass components.
- [agent_instructions/](https://github.com/CassetteTapeCrackle/musdk/blob/main/agent_instructions/README.md): Markdown playbooks for coding agents wiring a MuSDK app.
- [CONTRIBUTING.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/CONTRIBUTING.md), [SECURITY.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/SECURITY.md), [CHANGELOG.md](https://github.com/CassetteTapeCrackle/musdk/blob/main/CHANGELOG.md).

## License

MuSDK code, datasets, and configs are licensed under the GNU Affero General Public License v3.0
only ([LICENSE](https://github.com/CassetteTapeCrackle/musdk/blob/main/LICENSE)). Commercial
licensing is available on request: open an issue at
https://github.com/CassetteTapeCrackle/musdk/issues or contact
[@CassetteTapeCrackle](https://github.com/CassetteTapeCrackle).

Model weights are distributed separately under their own licenses (Laya base is Apache-2.0; Crivo
is CC-BY-NC-4.0 and requires attribution to `tardellirs`): see
[NOTICE](https://github.com/CassetteTapeCrackle/musdk/blob/main/NOTICE).
