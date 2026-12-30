# UI integration

You own the chat surface: how requests reach the agent, how asks and confirmations show, and how
session state persists.

## Steps

1. Start with the stock demo and a lexical backend to check wiring without a model. A third-party
   app needs `MUSDK_APPS=<module>` (or its `musdk.apps` entry point installed) so `--app <app>` is
   a valid choice.
2. Use the app's `view_state` hook for what the UI shows. Do not read app internals from the UI.
3. Show `ask` outcomes as questions and pending risky calls as confirm or cancel.
4. Persist sessions with `--session-file` and the JSON store in `session_store.py`.
5. To use your own UI instead of the stock demo, embed the agent (see below).

## Commands

```sh
pip install "musdk-ai[demo]"
MUSDK_APPS=<module> musdk serve --app <app> --lexical
MUSDK_APPS=<module> musdk serve --app <app> --backend laya-onnx \
  --model <artifact-dir> --calibration <config.json> --session-file runs/<app>-session.json \
  --host 127.0.0.1 --port 7860
musdk serve --help
```

In a source checkout, prefix with `uv run --extra demo` (and `--extra model` for ONNX backends),
for example `uv run --extra demo musdk serve --app <app> --lexical`.

- `--host` is the interface to bind. The default is `127.0.0.1`, local only.
- `--port` is the port to listen on.

## Embedding the agent in a custom UI

Build the agent once, then drive it with the `chat` helpers, which keep the pending ask or
confirmation between messages:

```python
from datetime import date
from musdk.backends.registry import build_backend
from musdk.contract.registry import get_app
from musdk.runtime import chat
from musdk.runtime.agent import Agent
from musdk.runtime.session_store import load_session, save_session

spec = get_app("<app>")
agent = Agent(spec.app, build_backend("lexical"))
session = chat.Session(spec.starting_state)
session, reply = chat.send(agent, session, "<user message>", date.today())
if session.can_confirm:
    session, reply = chat.confirm(spec.app, session, agent)  # on the user's confirm click
else:
    session, reply = chat.cancel(session)                     # on cancel
save_session("runs/<app>-session.json", session, "<app>")
```

- `chat.send` returns the new `Session` and the reply text. `session.pending` and `session.missing`
  tell the UI whether to show a question or a confirm and cancel pair.
- Wrap the backend in `CalibratedBackend` and pass a `Settings` object (for example a higher
  `act_at` for `delete`) when a calibration config exists.
- Replace the starting state with your live data through `state_from_snapshot`. Apply the returned
  `calls` to a real store after the turn, never inside `app.run`.

## Rules

- The UI never mutates app state directly. Every change goes through the agent and `app.run`.
- Keep gradio imports inside functions so tests run without it.
- Check the demo stays local (default host 127.0.0.1) unless a human asks otherwise. Never pass
  `--host 0.0.0.0` on your own.
