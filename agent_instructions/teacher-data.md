# Teacher data

You own teacher batches and the decision examples exported from them.

## Steps

1. Print the prompt and check it describes the app and its starting state correctly.
2. Generate one batch at a time into `data/train/<app>/batch_NN.json` (gitignored).
3. Validate each batch. Fix or drop invalid requests. Never relabel to fit a model.
4. Export decision examples from all valid batches.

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

- The teacher never sees dev, stress or sealed-set requests. Do not paste them into a prompt.
- Ask before each `--generate` call: it spends money on an external endpoint.
- Report counts from the export summary: examples written, requests kept, ids skipped.
