# Teacher data

You own teacher batches and the decision examples exported from them.

## Steps

1. For a third-party app, export `MUSDK_APPS=<module>` (or install its `musdk.apps` entry point)
   first. Without it every command below exits `2` with `invalid choice`.
2. Print the prompt and check it describes the app and its starting state correctly.
3. Generate one batch at a time into `data/train/<app>/batch_NN.json` (gitignored).
4. Validate each batch. Fix or drop invalid requests. Never relabel to fit a model.
5. Export decision examples from all valid batches. Keep request ids unique across batches: a
   repeated id (`v1`, `v2`) collapses request counts in `mix` and the row exporters.

## Commands

```sh
musdk teacher --app <app> --print-prompt --count 40
TEACHER_API_KEY=... musdk teacher --app <app> --generate --count 40 \
  --out data/train/<app>/batch_01.json --base-url <url> --model <name>
musdk teacher --app <app> --validate data/train/<app>/batch_01.json
musdk check --app <app> --file data/train/<app>/batch_01.json
musdk export --app <app> --file data/train/<app>/batch_01.json \
  --out data/train/<app>/decision_examples.jsonl
```

## Rules

- A `multi_step` record has 2 or 3 calls in `expected_calls`, in execution order, with
  `expected_pending` null and `expected_ask_for` empty. Every sequence must replay from
  `STARTING_STATE` through the app's `run`. A later step may use an item that an earlier step
  created, so check that your installed version accepts it (`musdk teacher --validate` and
  `musdk check` agree on the same file) before you rely on it.
- A `--generate` call that fails validation keeps the raw teacher reply instead of discarding it.
  The call was paid for: read the saved reply, fix the prompt or the app hooks, and rerun
  `--validate` on it before you spend on another `--generate`.

- The teacher never sees dev, stress or sealed-set requests. Do not paste them into a prompt.
- Ask before each `--generate` call: it spends money on an external endpoint.
- Report counts from the export summary: examples written, requests kept, ids skipped.
