# MuSDK™ models

MuSDK™ does not ship model weights in its wheel or its repository. A manifest inside the package
lists the artifacts it knows how to install, and `musdk models` installs them into a user cache.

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
| `backend` | The backend that runs it (`laya-onnx`, `crivo-onnx`) and the artifact layout it must have |
| `calibration` | The file in `musdk resources configs` fitted for this model |
| `license`, `license_note` | The license of the weights. Read it before you use or redistribute them |
| `status` | `pending-release`: the `url` is set but the release asset is not uploaded until the release is published. `published`: the asset is live. `staged`: no `url` yet |

## Licenses

The AGPL-3.0 license of the MuSDK code does not apply to model weights. Each model keeps its own:

- Crivo weights are CC-BY-NC-4.0: non-commercial use only, attribution required.
- Laya's base model is Apache-2.0.

`musdk models fetch` prints the license before it installs.

## Publishing a model (maintainers)

1. Build the artifact (`musdk build-onnx`) into a directory named after the model.
2. `python -m musdk.tools.stage_model --artifact DIR --out ARCHIVES --family F --backend B --license L ...`
   packs `<name>.tar.gz` and adds or updates the manifest entry with sizes and checksums.
3. Upload the archive as an asset of the GitHub release, set the entry's `url` (pass `--url`) and
   `status`, and release a new musdk version that carries the updated manifest.

Only the fine-tuned example models are distributed this way, never base models.
