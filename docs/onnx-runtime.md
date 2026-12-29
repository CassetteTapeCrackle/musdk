# MuSDK™ ONNX Runtime backends (weight-only int8)

Two CPU backends run fine-tuned models through ONNX Runtime without importing torch or
transformers at inference time. They need the `model` extra (`numpy`, `onnxruntime`, `tokenizers`).

- `laya-onnx` runs a Laya artifact (ModernBERT-large encoder).
- `crivo-onnx` runs a Crivo artifact.

Both use ONNX Runtime's `com.microsoft.MatMulNBits` weight-only int8 operator, so activations stay
in fp32. Quantizer settings: Laya block size 64, accuracy level 4. Crivo block size 32, accuracy
level 4, with the scorer kept in fp32.

## Artifact layout

| Backend | Files |
| --- | --- |
| `laya-onnx` | `model.onnx`, `model.onnx.data`, `rl_agent_config.json`, `tokenizer/tokenizer.json` |
| `crivo-onnx` | `model.onnx`, `model.onnx.data`, `config.json`, `tokenizer.json`, `tokenizer_config.json` |

`model.onnx` holds the graph and `model.onnx.data` the external weights. `musdk doctor --model DIR
--backend laya-onnx --verify` checks the layout and the `checksums.json` next to the files.

## Get an artifact

    musdk models list
    musdk models fetch NAME            # verified install into the user cache
    musdk models path NAME

See [models.md](models.md) for the manifest, the cache and the licenses.

## Build one

The build tools need the `onnx` extra (torch, transformers, safetensors, onnx, numpy). The Laya
exporter and quantizer are vendored from `github.com/gqgs/laya-onnx` (Apache-2.0) in
`musdk/tools/laya_onnx/`.

    musdk build-onnx --family laya --checkpoint path/to/laya-checkpoint --out out/laya-onnx-int8
    musdk build-onnx --family crivo --checkpoint path/to/crivo-checkpoint --out out/crivo-onnx-int8

`--dry-run` prints the exact command. A successful build writes `checksums.json`. If torch lives in
another interpreter, pass `--python /path/to/python`; that interpreter needs musdk installed.

## Run one

    musdk eval --app todo --file "$(musdk resources data)/todo/dev/requests.json" \
      --backend laya-onnx --model "$(musdk models path NAME)" \
      --calibration "$(musdk resources configs)/laya-v2.json" --reasoning

The chat demo takes the same flags: `musdk serve --backend laya-onnx --model DIR`. Use
`--backend crivo-onnx` and a Crivo calibration config for Crivo. A calibration config belongs to
the model it was fitted on: refit with `musdk calibrate` for your own model.

## Notes

- Disable tokenizer truncation for both backends. Laya's `tokenizer.json` ships truncation at 48
  tokens, and the backend calls `no_truncation()` before explicit truncation.
- Do not use `laya.load(..., backend="onnx")` in the lean path: importing transformers and torch
  costs a large amount of memory even though only ONNX Runtime executes the graph.
- Crivo's artifact keeps its original fp32 embeddings and fp32 scorer. Only encoder MatMul weights
  are weight-only int8.
- Memory and latency depend on your hardware. Measure with your own command (`/usr/bin/time -v` on
  Linux, `/usr/bin/time -l` on macOS) before relying on a number.
