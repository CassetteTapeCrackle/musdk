# App adapter

You own the connector, its `AppSpec` hooks and the hand-labelled dev set.

## Steps

1. Read `musdk/contract/schema.py` and one existing connector (`musdk/apps/todo/__init__.py` or
   `musdk/apps/table/__init__.py`).
2. Write your adapter in your own module, such as `my_app/musdk_app.py`. Never write it inside
   `musdk/apps/<app>/`: that folder belongs to the built-in apps.
   - a frozen state dataclass with tuples, `STARTING_STATE` and `state_from_snapshot`;
   - `TOOLS`, each with a risk (`add`, `edit`, `delete`) and typed arguments: set `Arg.value_type`
     (`int`, `str` or `date`) for any argument that is not a string or a date, such as an integer
     item id, so session save and load keep the value type;
   - `run(state, tool, args)` that returns a new state or raises `AppError`;
   - `snapshot(state)` and `item_options` for every item kind your arguments use.
3. Build the `AppSpec` with its four optional constructor fields (`label_hook`, `query_hook`,
   `view_hook`, `teacher_hook`) and call `register_app(spec)`. Fill `LanguageHints` only for the
   words your app needs: an app without hints gets generic behavior.
4. Make `musdk` load the module. Without this step every command below exits `2` with
   `invalid choice` for your app name. Pick one:
   - `MUSDK_APPS=my_app.musdk_app musdk apps` (comma-separated module names, imported at start-up;
     the module must be importable, for example with `PYTHONPATH=.`);
   - an entry point in your `pyproject.toml`, loaded when the package is installed:

     ```toml
     [project.entry-points."musdk.apps"]
     my_app = "my_app.musdk_app"
     ```

     A module runs `register_app` on import. A callable entry point (`my_app.musdk_app:register`)
     is called after it loads.

   Keep `MUSDK_APPS` exported in every shell, CI job and `musdk pipeline` run. A module that only
   defines `register()` without calling it registers nothing.
5. Write `data/<app>/requests.json` (or `data/<app>/dev/requests.json` and
   `data/<app>/stress/requests.json` once you have both sets) with `reference_date` and the four categories:
   `complete_single`, `multi_step`, `missing_value`, `impossible`. Keep about 15% each of
   missing-value and impossible requests.
6. Generate known cases from your own labelled data with `musdk known-cases`.
7. Add tests: immutable state, rejected calls, snapshot round trip, option labels, a session
   save and load that includes a pending call.

## Purity rules for `run`

- `run` must be pure. No database write, API call, file write or other side effect, because the
  reasoning layer (`search`, `split`, known cases) calls it speculatively on copies of the state
  and discards the result.
- State must survive `copy.deepcopy` and serialize to JSON through `snapshot` and
  `state_from_snapshot`.
- For a real backing store, keep a pure in-memory mirror of the data. Apply the `calls` the agent
  returns to the real store after the turn, outside `run`.
- Set `Arg.value_type` on every argument that is not a plain string or date, such as integer ids,
  so values keep their type through the JSON session file.

## Commands

```sh
export MUSDK_APPS=my_app.musdk_app   # or install the package with a musdk.apps entry point
musdk apps
musdk check --app <app> --file data/<app>/requests.json --lexical
musdk teacher --app <app> --print-prompt --count 5
musdk known-cases --app <app> --file data/<app>/requests.json --out models/<app>/known_cases.json
```

## Done when

- `musdk apps` lists your app.
- `musdk check` passes: oracle 100%, 0 wrong actions.
- `musdk teacher --print-prompt` shows your tools and starting state in plain text.
- No shared module gained an `if app == "<app>"` branch.
