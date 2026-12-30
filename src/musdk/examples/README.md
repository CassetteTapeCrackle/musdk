# MuSDK™ examples

Everything here is installed with the package. `musdk resources examples` prints this folder.

    DATA="$(musdk resources data)"
    EXAMPLES="$(musdk resources examples)"
    RECIPES="$(musdk resources recipes)"

## Lexical demos (no model, no download)

    musdk serve --lexical                      # needs: pip install "musdk-ai[demo]"
    musdk serve table --lexical
    musdk serve --lexical --session-file my-session.json   # keeps the chat across restarts

`musdk serve` defaults to the `todo` app; the full form `musdk serve --app todo --lexical` still works.

The chat shows what the agent did, asks for a missing value, and asks you to confirm or cancel a
risky call. Open http://127.0.0.1:7860.

## Notes app (a third app, as a plugin)

`notes_app/` is a complete app: connector, hooks, hints and a labelled dataset. It registers itself
when its module is named in `MUSDK_APPS`:

    export MUSDK_APPS=musdk.examples.notes_app.app
    musdk check --app notes --file "$EXAMPLES/notes_app/data/requests.json" --lexical
    musdk serve --app notes --lexical

Copy `notes_app/app.py` as the starting point for your own app and put it on `PYTHONPATH`. Its
`run` is pure: an app on a real database keeps it that way and commits the returned calls itself.
`docs/sdk-guide.md` section 11 embeds this notes app in a Python program on top of SQLite.

## Recipes

    musdk pipeline todo-smoke --only check,eval
    musdk pipeline table-smoke --only check,eval
    musdk pipeline todo-smoke --dry-run      # print every command

A bundled recipe is named without its folder or `.json`. A full path (`--recipe "$RECIPES/todo-smoke.json"`)
works too.

Each run writes `runs/<name>/provenance.json` in the current directory.

## Known cases

`known_cases/todo.json` and `known_cases/table.json` show the known-case file format. They are
built from the dev sets, so never score the dev sets with them. Build your own from training
batches (`musdk known-cases --file data/train/...`), not from the dev or stress set you score. See
`known_cases/README.md`.

## Model demos (Laya and Crivo ONNX)

`musdk models list` shows four published ONNX artifacts:

- **General base starters (`v0.1.0a2`):** `laya-base-onnx-int8` (Apache-2.0) and
  `crivo-68m-base-onnx-int8` (CC-BY-NC-4.0), un-fine-tuned ONNX starters for Tier 1 and Tier 2
  calibration on any new app.
- **To-do example fine-tunes (`v0.1.0a1`):** `laya-v2-pruned2-onnx-int8` and
  `crivo-68m-v2-onnx-int8`, fine-tuned and calibrated for the `todo` app only. Do not run the `v2`
  models on another app: they pick wrong actions out of domain.

Use the `v2` models below with `--app todo` to see a fine-tuned demo, fetch a base starter for
Tier 1 or Tier 2 on another app, or fine-tune a base model from Hugging Face for Tier 3
(`docs/fine-tuning-guide.md`).

Model weights are not in the wheel. Install the `model` extra, then fetch an artifact. It downloads
from the GitHub Release; offline, pass the archive you were given with `--from`:

    pip install "musdk-ai[model,demo]"
    musdk models list
    musdk models fetch laya-v2
    musdk models fetch laya-v2 --from /path/to/laya-v2-pruned2-onnx-int8.tar.gz   # offline
    musdk doctor --model laya-v2 --verify

    musdk eval --model laya --file stress --reasoning
    musdk serve --model laya
    musdk ui --model laya

`--model laya` picks the installed Laya model fitted for the app, and brings its calibration along.
The explicit form still works:

    musdk eval --app todo --file "$DATA/todo/dev/requests.json" --backend laya-onnx \
      --model "$(musdk models path laya-v2-pruned2-onnx-int8)" \
      --calibration "$(musdk resources configs)/laya-v2.json" --reasoning

For Crivo, use `crivo-v2` (`crivo-68m-v2-onnx-int8`), `--backend crivo-onnx` and `crivo-68m-v2.json`. Crivo weights
are CC-BY-NC-4.0 (non-commercial, attribution to `tardellirs`, see `docs/models.md`). The calibration configs belong to the models they were fitted
on. See `docs/models.md` in the repository for the manifest and licenses.
