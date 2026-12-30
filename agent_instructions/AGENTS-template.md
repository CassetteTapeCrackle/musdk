# <project name>

<One sentence: which app, which backend, what the agent does for the user.>

Workflow and commands: `docs/sdk-guide.md`. Role playbooks: `agent_instructions/`.

## Rules

1. **The contract is the source of truth.** The connector in your own module (`<module>`, for
   example `my_app/musdk_app.py`) and its `AppSpec` define tools, arguments, risks and labels.
   Change data to match the contract, or change the contract on purpose and say so. Never patch
   shared code to make one app pass, and never write your connector inside `musdk/apps/<app>/`.
2. **Run `musdk check` on every dataset you touch.** The oracle must score 100% with 0 wrong
   actions before any model run.
3. **Never touch the sealed test set.** Keep it in a folder named `heldout/` (`musdk` refuses those
   paths). Do not open, list, quote or summarise it, and do not use it for training, calibration,
   thresholds or prompts. A human runs the final evaluation, once.
4. **No unverified claims.** Every number in a doc, commit or PR comes from a command run in this
   session. Quote the command next to the number. Say what you did not run.
5. **Confirm destructive actions.** Ask before deleting files, overwriting a model or report,
   rewriting git history, pushing, merging or calling a paid endpoint.
6. **Keep `app.run` pure.** `run` returns a new state and never mutates its input. It makes no
   database, API or file write, because the reasoning layer calls it speculatively. State is
   `copy.deepcopy`-able and JSON-serializable. Set `Arg.value_type` on every argument that is not a
   plain string or date. Tests cover it.
7. **Weights and generated data stay out of git.** `models/`, `runs/` and `data/train/` are
   gitignored. Add any new generated kind to `.gitignore`.

## Project facts

- App name: `<app>`
- Plugin: `MUSDK_APPS=<module>` or the `musdk.apps` entry point in `pyproject.toml`. Export it in
  every shell and CI job, or each `musdk` command exits `2` with `invalid choice`.
- Dev set: `data/<app>/requests.json` (<N> requests)
- Stress set: `<path or none>`
- Champion report: `<path>`
- Recipe: `<path>`
