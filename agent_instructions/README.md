# Agent role playbooks for MuSDK™ projects

Plain Markdown playbooks for any coding agent or harness working on a MuSDK™ project. Each
file is one role: what it owns, the commands it runs, and when it is done. Copy
`AGENTS-template.md` to the root `AGENTS.md` of a new app project and fill in the blanks.

| Role | File | Owns |
| --- | --- | --- |
| App adapter | [app-adapter.md](app-adapter.md) | The connector, its hooks and the dev set |
| Teacher data | [teacher-data.md](teacher-data.md) | Teacher batches and decision examples |
| Tuning and evaluation | [tuning-evaluation.md](tuning-evaluation.md) | Fine-tune, calibration, eval reports, gates |
| UI integration | [ui-integration.md](ui-integration.md) | The chat surface and session state |
| Review and release | [review-release.md](review-release.md) | Review, artifact checks, release notes |

The full workflow and command reference are in [../docs/sdk-guide.md](../docs/sdk-guide.md).

Rules that apply to every role:

- A third-party app must be registered before any `musdk` command accepts `--app <app>`. Export
  `MUSDK_APPS=<module>` (comma-separated module names that call `register_app` on import) or install
  your package with a `musdk.apps` entry point. Without one, commands exit `2` with `invalid choice`.
  Keep it set in every shell and CI job.
- The app contract (`musdk/contract/schema.py` plus the app's `AppSpec`) is the source of truth.
- `app.run` is pure: no database, API or file side effects, and state that is `copy.deepcopy`-able
  and JSON-serializable.
- Run `musdk check` before and after any change to a connector or a dataset.
- Never open, list, quote, train, calibrate or tune on a sealed test set. Keep it in a folder named
  `heldout/`: `musdk` refuses those paths. A human runs the final evaluation once.
- Report only numbers a command printed in this session, with the command.
