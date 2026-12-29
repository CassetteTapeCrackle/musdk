# Security policy

MuSDK™ is alpha software. Report a vulnerability privately, not in a public issue: use the
private vulnerability reporting of https://github.com/CassetteTapeCrackle/musdk (the "Report a
vulnerability" button under the Security tab), or contact GitHub user @CassetteTapeCrackle. Include what you ran, what you expected and what
happened.

## What to know when you use MuSDK

- **Plugins run code.** `MUSDK_APPS`, `MUSDK_BACKENDS` and `MUSDK_MODELS` import
  the modules they name, and `musdk.apps`, `musdk.backends` and `musdk.models` entry points load
  installed packages, with your privileges. Only name modules you trust.
- **Model archives are verified, not trusted.** `musdk models fetch` checks the archive's sha256
  against the manifest packaged with musdk, rejects archives with links or paths outside the
  target directory, and verifies every file. A manifest you did not install from a trusted source
  is only as trustworthy as that source.
- **Recipes run commands.** A recipe's `train.command` is run as written. Read a recipe before you
  run it.
- **The chat demo is local.** `musdk serve` binds to localhost by default and has no authentication.
  Do not expose it to a network.
- **Teacher generation sends data.** `musdk teacher --generate` posts prompts to the endpoint you
  name, with the key in `TEACHER_API_KEY`. Do not put private data in an app's starting state.

## Supported versions

Only the latest release receives fixes while the project is in alpha.
