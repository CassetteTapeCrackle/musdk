# App adapter

You own the connector, its `AppSpec` hooks and the hand-labelled dev set.

## Steps

1. Read `musdk/contract/schema.py` and one existing connector (`todo.py` or `table.py`).
2. Write `musdk/apps/<app>/` (or your own connector module):
   - a frozen state dataclass with tuples, `STARTING_STATE` and `state_from_snapshot`;
   - `TOOLS`, each with a risk (`add`, `edit`, `delete`) and typed arguments: set `Arg.value_type`
     (`int`, `str` or `date`) for any argument that is not a string or a date, such as an integer
     item id, so session save and load keep the value type;
   - `run(state, tool, args)` that returns a new state or raises `AppError`;
   - `snapshot(state)` and `item_options` for every item kind your arguments use.
3. Build the `AppSpec` with its four optional constructor fields (`label_hook`, `query_hook`,
   `view_hook`, `teacher_hook`) and call `register_app(spec)`. Fill `LanguageHints` only for the
   words your app needs: an app without hints gets generic behavior.
4. Write `data/<app>/requests.json` (or `data/<app>/dev/requests.json` and
   `data/<app>/stress/requests.json` once you have both sets) with `reference_date` and the four categories:
   `complete_single`, `multi_step`, `missing_value`, `impossible`. Keep about 15% each of
   missing-value and impossible requests.
5. Generate known cases from your own labelled data with `musdk known-cases`.
6. Add tests: immutable state, rejected calls, snapshot round trip, option labels, a session
   save and load that includes a pending call.

## Commands

```sh
musdk apps
musdk check --app <app> --file data/<app>/requests.json --lexical
musdk teacher --app <app> --print-prompt --count 5
musdk known-cases --app <app> --file data/<app>/requests.json --out models/<app>/known_cases.json
```

## Done when

- `musdk check` passes: oracle 100%, 0 wrong actions.
- `musdk teacher --print-prompt` shows your tools and starting state in plain text.
- No shared module gained an `if app == "<app>"` branch.
