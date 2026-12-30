# ui/

The MuSDK™ desktop demos and the reusable Liquid Glass widget they are built on.

This folder is not part of the `musdk-ai` Python wheel. Documentation also stays out of the wheel.

## Run the demo apps

```sh
uv sync --extra desktop          # pywebview, for the native window
uv run musdk ui                  # To-do app
uv run musdk ui table            # Table app
uv run musdk ui table --browser  # Table app in a browser tab, no pywebview
```

`musdk ui [APP]` runs `ui/app.py` from a checkout. The launchers still work too:
`uv run python ui/todo_app.py`, `uv run python ui/table_app.py` and `uv run python ui/app.py --app table`.

Options, for any app:

- `--browser`: open a browser tab on a local server instead of a window. Needs no pywebview.
- `--model crivo|laya|lexical`: the starting model. The default is the first one installed. A manifest
  alias such as `crivo-base` works when it is the model the app uses.
  Crivo and Laya follow the app: the to-do app uses the `v2` fine-tunes (`laya-v2`, `crivo-v2`) and
  every other app uses the base starters (`laya-base`, `crivo-base`). They need their ONNX weights
  (`musdk models fetch laya-v2`) and `uv sync --extra model`.
  The model switcher in the top bar shows the exact command for a model that is not installed yet.
- `--glass clear|white`: the widget finish. Clear is the default; the top bar toggles it live.
- `--reasoning` / `--no-reasoning`: run the reasoning layer (default: on; the top bar toggles it live).
- `--known-cases`: replay the bundled known-case store (implies `--reasoning`; the top bar toggles it live).
- `--known-cases-file PATH`: load a custom known-cases JSON file, or a bundled one by name such as
  `todo` (implies `--known-cases` and `--reasoning`).
- `--session-file PATH`: keep the chat session across restarts in a JSON file.

`ui/app.py` holds the backend. The same methods answer `window.pywebview.api` in the window and
the `/api/*` JSON endpoints in browser mode. The page (`index.html`, `demo.css`, `demo.js`) shows
the app view, the MuSDK widget and a Stats side panel that polls memory, model load time, request
latency and the closed-question trace of the last turn every 500 ms.

## Reuse the Liquid Glass elements

The elements are plain ES modules with no dependencies:

- `src/musdkWidget.js` and `src/musdkWidget.css`: `createMuSDKWidget(mountEl, options)` mounts a
  jelly pill that opens a rigid chat box with a Confirm / Cancel gate, sample chips and a composer.
  Pick `finish: "clear"` or `"white"`, feed it with `setMessages`, `setPending`, `setBusy` and
  `setSamples`, hear the user through `onSend`, `onConfirm` and `onCancel`, and call
  `refreshBackdrop()` when the content behind it changes.
- `src/liquidGlass.js`: the WebGL2 refraction engine and `attachLiquidGlass(shell, canvas, options)`
  for any element, with a CSS fallback when WebGL2 is missing.
- `src/jellyBody.js`: the firm jelly deformation behind the pill's squash and stretch.

`components.html` shows every element on light and dark surfaces in both finishes. Open it through
any static server, for example `uv run musdk ui --browser` and then `/components.html`.
