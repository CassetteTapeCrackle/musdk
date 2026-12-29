# Calibration configs

Each file holds the temperatures and risk thresholds fitted for one fine-tuned model on the
to-do app's dev set (`musdk calibrate` writes the same shape). Pass one to `--calibration`.

| File | Model family | Notes |
| --- | --- | --- |
| `laya-v2.json` | Laya (ModernBERT-large, 421M) | Matches the `laya-v2-pruned2-onnx-int8` model entry |
| `crivo-68m-v2.json` | Crivo 68M | Matches the `crivo-68m-v2-onnx-int8` model entry |
| `crivo-17m-v2.json` | Crivo 17M | No packaged artifact |
| `laya-421m.json`, `crivo-68m.json`, `crivo-17m.json` | earlier fits | Kept for reproducing older runs |

A config is only valid for the model it was fitted on. Refit with `musdk calibrate` for any other
model or app. The configs are data written by the project author and ship under the AGPL-3.0-only, like the code. Model weights keep their own licenses (Crivo CC-BY-NC-4.0, Laya Apache-2.0): see `NOTICE`.
