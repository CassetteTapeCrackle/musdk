# MuSDK™ models

MuSDK™ does not ship model weights in its wheel or its repository. A manifest inside the package
lists the artifacts it knows how to install, and `musdk models` installs them into a user cache.

## What is in the manifest

Two artifacts, `crivo-68m-v2-onnx-int8` and `laya-v2-pruned2-onnx-int8`. Both are example
fine-tunes for the `todo` app, and each calibration file (`crivo-68m-v2.json`, `laya-v2.json`) was
fitted on the to-do dev set. They are not general-purpose models. Nothing in the manifest suits a
new app: on another app they pick wrong actions (an audit run of Crivo on a third-party expense app
deleted the wrong item without asking), and `musdk models list` shows no other entry. Use them to
try the runtime and to see the artifact layout, not as a starting point for your own agent.

To start a new app, take a base model from Hugging Face, fine-tune it on your app's data and build
your own artifact:

| Family | Base model | License | Extras |
| --- | --- | --- | --- |
| Laya | `convaiinnovations/laya` | Apache-2.0 | `laya` (backend), `train` (fine-tune and build) |
| Crivo 68M | `tardellirs/crivo-68m` | CC-BY-NC-4.0 | `train` (fine-tune and build) |

The bundled trainers are `musdk/tools/finetune_laya.py` and `musdk/tools/finetune_crivo.py`. See
[fine-tuning-guide.md](fine-tuning-guide.md). A third ONNX backend, `bekko`, runs a Bekko model
folder (a release's `onnx_browser/` directory from `github.com/hotchpotch/bekko-system-one`, MIT); it
is not in the manifest, so you point `--model` at the folder yourself.

## Commands

    musdk models list [--json]               # name, backend, license, status, download size, installed
    musdk models fetch NAME [--from ARCHIVE] # download or copy, verify, install into the cache
    musdk models path NAME                   # the installed directory
    musdk doctor --model NAME --verify       # layout and checksums of an installed model

The cache is `~/.cache/musdk/models/<name>`. Set `MUSDK_CACHE_DIR` to move it (`models/` is added
under it).

## How fetch verifies

`manifest.json` lists, for each model, the archive (name, size, sha256, URL) and every file inside
it with its sha256. `fetch` downloads or copies the archive, rejects it if its sha256 does not match
the manifest, extracts it into a temporary directory (refusing links and paths that leave the
directory), checks the backend's artifact layout and every file checksum, and only then moves it to
`<cache>/<name>`. A model that exists and verifies is reused. A broken one needs `--force`.

Entries point at GitHub Release assets of this repository:
`https://github.com/CassetteTapeCrackle/musdk/releases/download/v0.1.0a1/<archive-name>`. Pass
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

Only the fine-tuned example models are distributed this way, never base models.
