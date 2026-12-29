# Bundled datasets

Labelled request sets for the two built-in apps. Each record holds a request, the expected calls
or outcome (done, ask or decline) and a category. `musdk check` validates a set against its app
contract and replays it with the oracle.

| Path | Purpose |
| --- | --- |
| `todo/dev/` | Development sets for the to-do app (50, 147 and 294 requests) and the saved fold maps used to tune and validate without leakage |
| `todo/stress/` | Out-of-format requests that stress the compiler and the reasoning layer (32 and 80 requests) |
| `table/requests.json` | Development set for the table app (14 requests) |

Use these for development, calibration and regression checks. Do not use a set you score on as
training data. The sets are written by the project author and ship under the AGPL-3.0-only, like the code.
