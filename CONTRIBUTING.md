# Contributing to MuSDK™

Thanks for helping. MuSDK™ is licensed under the AGPL-3.0-only (see [LICENSE](LICENSE)). By
contributing you agree that your contribution is released under the same license, and that the
maintainer (GitHub @CassetteTapeCrackle) may also offer the project under commercial terms
(see [NOTICE](NOTICE)). Issues and pull requests go to https://github.com/CassetteTapeCrackle/musdk.

## Set up

    git clone https://github.com/CassetteTapeCrackle/musdk.git && cd musdk
    uv sync --extra model --all-groups
    uv run pytest -q
    uv run ruff check .

Python 3.11 or newer. The default test run builds the wheel and installs it in a clean virtual
environment (`tests/test_wheel_install.py`, marked `wheel`, needs `uv`). Skip it while iterating with
`uv run pytest -q -m "not wheel"`.

## Ground rules

- Keep changes small and focused. One behavior change per pull request.
- Add or update a test for every behavior change and every bug fix.
- Run `uv run pytest -q` and `uv run ruff check .` before you open a pull request.
- Do not commit model weights, checkpoints, generated training data, run reports or secrets. The
  `.gitignore` covers the usual folders. `tests/test_public_tree.py` rejects private paths, sealed
  test sets and weights in tracked files.
- Never add or use a file under a `heldout/` folder: it is reserved for sealed test sets, and the
  tools refuse those paths.
- Prose in docs, comments and commit messages avoids em dashes and en dashes. Use a colon, parentheses
  or two sentences.
- The app contract is the source of truth. Do not patch shared code to make one app pass. Extend the
  contract or the app's hooks instead.

## Adding an app, a backend or a model family

Each has a plugin hook and needs no edit to shared files: see [docs/sdk-guide.md](docs/sdk-guide.md)
and [docs/architecture.md](docs/architecture.md). Start with `musdk check`: it fails until labels,
option labels and the contract agree.

## Reporting bugs

Open an issue with the command you ran, its output and `musdk doctor --json`. For a security issue,
follow [SECURITY.md](SECURITY.md) instead.
