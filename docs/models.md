# MuSDK™ models

MuSDK™ does not ship model weights in its wheel or its repository. A manifest inside the package
lists the artifacts it knows how to install, and `musdk models` installs them into a user cache.

## What is in the manifest

Four published ONNX artifacts live in the manifest (`musdk models list`):

| Artifact | Purpose | Backend | License | Calibration |
| --- | --- | --- | --- | --- |
| `laya-base-onnx-int8` | General base starter (`convaiinnovations/laya`, not fine-tuned) | `laya-onnx` | Apache-2.0 | None (fit with `musdk calibrate`) |
| `crivo-68m-base-onnx-int8` | General base starter (`tardellirs/crivo-68m`, not fine-tuned) | `crivo-onnx` | CC-BY-NC-4.0 | None (fit with `musdk calibrate`) |
| `laya-v2-pruned2-onnx-int8` | Example fine-tune for the `todo` app only | `laya-onnx` | Apache-2.0 | `laya-v2.json` (`todo` only) |
| `crivo-68m-v2-onnx-int8` | Example fine-tune for the `todo` app only | `crivo-onnx` | CC-BY-NC-4.0 | `crivo-68m-v2.json` (`todo` only) |

Do not run the two `v2` to-do models on a different app: they were fine-tuned and calibrated on the
to-do dev set and will pick wrong actions out of domain. For a new app at Tier 1 or Tier 2, fetch a
base ONNX starter (`laya-base-onnx-int8` or `crivo-68m-base-onnx-int8`) and fit calibration on your
own dev set with `musdk calibrate`.

For Tier 3 (app-specific fine-tuning), take a base PyTorch checkpoint from Hugging Face, fine-tune
it on your app's data and build your own ONNX artifact:

| Family | Base model | License | Extras |
| --- | --- | --- | --- |
| Laya | `convaiinnovations/laya` | Apache-2.0 | `laya` (backend), `train` (fine-tune and build) |
| Crivo 68M | `tardellirs/crivo-68m` | CC-BY-NC-4.0 | `train` (fine-tune and build) |

The bundled trainers are `musdk/tools/finetune_laya.py` and `musdk/tools/finetune_crivo.py`. See
[fine-tuning-guide.md](fine-tuning-guide.md). A third ONNX backend, `bekko`, runs a Bekko model
folder (a release's `onnx_browser/` directory from `github.com/hotchpotch/bekko-system-one`, MIT); it
is not in the manifest, so you point `--model` at the folder yourself.

## Commands

    musdk models list [--json]                        # name, alias, backend, license, status, download size, installed
    musdk models fetch NAME [--app APP] [--from ARCHIVE]  # download or copy, verify, install into the cache
    musdk models path NAME [--app APP]                # the installed directory
    musdk doctor --model NAME [--app APP] --verify    # layout and checksums of an installed model

`NAME` is the full manifest name or a short alias:

| Alias | Model |
| --- | --- |
| `laya-v2`, `laya-todo` | `laya-v2-pruned2-onnx-int8` |
| `crivo-v2`, `crivo-todo` | `crivo-68m-v2-onnx-int8` |
| `laya-base` | `laya-base-onnx-int8` |
| `crivo-base` | `crivo-68m-base-onnx-int8` |
| `laya`, `crivo` | the model fitted for the app, else the base starter (needs `--app` on `models` and `doctor`; defaults to `todo` on `eval`, `calibrate`, `serve` and `ui`) |

`musdk models list` prints the alias of each model. `musdk eval --model laya`, `musdk serve --model laya`
and `musdk ui --model laya` pick the same way and apply the model's bundled calibration. `musdk ui table`
therefore offers the base starters, and `musdk ui` (to-do) offers the `v2` fine-tunes. Full names and
explicit `--backend`, `--model PATH` and `--calibration` flags still work.

The cache is `~/.cache/musdk/models/<name>`. Set `MUSDK_CACHE_DIR` to move it (`models/` is added
under it).

## How fetch verifies

`manifest.json` lists, for each model, the archive (name, size, sha256, URL) and every file inside
it with its sha256. `fetch` downloads or copies the archive, rejects it if its sha256 does not match
the manifest, extracts it into a temporary directory (refusing links and paths that leave the
directory), checks the backend's artifact layout and every file checksum, and only then moves it to
`<cache>/<name>`. A model that exists and verifies is reused. A broken one needs `--force`.

Entries point at GitHub Release assets of this repository
(`https://github.com/CassetteTapeCrackle/musdk/releases/download/<tag>/<archive-name>`, using
`v0.1.0a1` for the to-do example fine-tunes and `v0.1.0a2` for the base ONNX starters). Pass
`--from ARCHIVE_PATH_OR_URL` to install from an archive you obtained elsewhere; the same checks apply.

## What each entry is for

| Field | Meaning |
| --- | --- |
| `backend` | The backend that runs it (`laya-onnx`, `crivo-onnx`) and the artifact layout it must have. `bekko` has a layout too (see [onnx-runtime.md](onnx-runtime.md)) but no manifest entry |
| `calibration` | The file in `musdk resources configs` fitted for this model |
| `license`, `license_note` | The license of the weights. Read it before you use or redistribute them |
| `status` | `published`: the release asset is live at `url`. `staged`: the entry exists but has no `url` yet, so `fetch` needs `--from ARCHIVE` |

## Licenses

The AGPL-3.0 license of the MuSDK code does not apply to model weights. Each model keeps its own:

- Crivo weights are CC-BY-NC-4.0: non-commercial use only, attribution required. This covers the
  base `tardellirs/crivo-68m` and everything fine-tuned or quantized from it, including
  `crivo-68m-v2-onnx-int8` and your own fine-tunes.
- Laya's base model `convaiinnovations/laya` is Apache-2.0.

`musdk models fetch` prints the license before it installs.

### Attribution for Crivo (CC-BY-NC-4.0)

Keep this with any copy, redistribution or derivative of a Crivo model:

- Creator: `tardellirs`
- Title: crivo-68m
- Source: https://huggingface.co/tardellirs/crivo-68m
- License: Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0),
  https://creativecommons.org/licenses/by-nc/4.0/
- Changes: the weights were fine-tuned by the MuSDK author for the to-do app, then quantized to
  weight-only int8 ONNX (MatMulNBits, block size 32, fp32 scorer and embeddings). If you fine-tune
  or quantize further, add your own changes to this line.

The same notice is in `NOTICE`.

## Publishing a model (maintainers)

1. Build the artifact (`musdk build-onnx`) into a directory named after the model.
2. `python -m musdk.tools.stage_model --artifact DIR --out ARCHIVES --family F --backend B --license L ...`
   packs `<name>.tar.gz` and adds or updates the manifest entry with sizes and checksums.
3. Upload the archive as an asset of the GitHub release, set the entry's `url` (pass `--url`) and
   `status`, and release a new musdk version that carries the updated manifest.
