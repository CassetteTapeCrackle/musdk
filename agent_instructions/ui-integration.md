# UI integration

You own the chat surface: how requests reach the agent, how asks and confirmations show, and how
session state persists.

## Steps

1. Start with the stock demo and a lexical backend to check wiring without a model.
2. Use the app's `view_state` hook for what the UI shows. Do not read app internals from the UI.
3. Show `ask` outcomes as questions and pending risky calls as confirm or cancel.
4. Persist sessions with `--session-file` and the JSON store in `session_store.py`.

## Commands

```sh
uv run --extra demo musdk serve --app <app> --lexical
uv run --extra demo --extra model musdk serve --app <app> --backend laya-onnx \
  --model <artifact-dir> --calibration <config.json> --session-file runs/<app>-session.json
musdk serve --help
```

## Rules

- The UI never mutates app state directly. Every change goes through the agent and `app.run`.
- Keep gradio imports inside functions so tests run without it.
- Check the demo stays local (default host 127.0.0.1) unless a human asks otherwise.
