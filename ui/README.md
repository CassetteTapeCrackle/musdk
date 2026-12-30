# ui/

The MuSDK™ desktop demos and the reusable Liquid Glass widget they are built on.

This folder is not part of the `musdk-ai` Python wheel. Documentation also stays out of the wheel.

<p align="center">
  <img src="https://raw.githubusercontent.com/CassetteTapeCrackle/musdk/main/assets/ui-components.png" alt="MuSDK Liquid Glass components on warm paper and darkroom surfaces" width="100%">
</p>

## Run the demo apps

```sh
uv sync --extra model --extra desktop   # pywebview for native windows, ONNX runtime for local models
uv run musdk ui                         # To-do app
uv run musdk ui table                   # Table app
uv run musdk ui --browser               # Open in a browser tab (needs no pywebview)
```

Direct script entry points (`uv run python ui/todo_app.py`, `uv run python ui/table_app.py`) take
the same flags:

- `--browser`: open a browser tab on a local server instead of a native window (needs no pywebview).
- `--model crivo|laya|lexical|<alias>`: the starting model, for example `crivo-base` or `laya-base`
  (defaults to the first installed model that fits the app). The top bar shows the exact fetch
  command for any model that is not installed yet.
- `--glass clear|white`: widget finish (`clear` by default; toggle live in the top bar).
- `--reasoning` / `--no-reasoning`: run the reasoning layer (on by default; toggle live).
- `--known-cases`: replay the bundled known-case store (implies `--reasoning`; toggle live).
- `--known-cases-file PATH`: load a custom known-cases JSON file or bundled app name.
- `--session-file PATH`: persist the chat session across restarts in a JSON file.

`ui/app.py` holds the backend. The same methods answer `window.pywebview.api` in native windows and
the `/api/*` JSON endpoints in browser mode. The page (`index.html`, `demo.css`, `demo.js`) renders
the app view, the MuSDK Liquid Glass widget, and a live Stats side panel polling RSS memory, model
load time, request latency, and the closed-question trace of the last turn every 500 ms.

<p align="center">
  <img src="https://raw.githubusercontent.com/CassetteTapeCrackle/musdk/main/assets/ui-demo.png" alt="MuSDK desktop demo app with live telemetry" width="100%">
</p>

## Reuse the Liquid Glass elements

The elements are plain ES modules with zero dependencies:

- `src/musdkWidget.js` and `src/musdkWidget.css`: `createMuSDKWidget(mountEl, options)` mounts a
  jelly pill that opens a rigid chat box with a Confirm / Cancel gate, sample chips, and a composer.
  Pick `finish: "clear"` or `"white"` and `surfaceTone: "light"` or `"dark"`, drive state with
  `setMessages`, `setPending`, `setBusy`, and `setSamples`, listen through `onSend`, `onConfirm`,
  and `onCancel`, and call `refreshBackdrop()` when the content behind it changes.
- `src/liquidGlass.js`: WebGL2 refraction engine and `attachLiquidGlass(shell, canvas, options)`
  for any element, with an automatic CSS fallback when WebGL2 is absent.
- `src/jellyBody.js`: firm jelly deformation behind the pill's squash and stretch.

`components.html` previews every element on warm paper and darkroom surfaces in both finishes. Run
`uv run musdk ui --browser` and open `/components.html` in the same local server.
