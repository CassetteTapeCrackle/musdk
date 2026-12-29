# Working on MuSDK™ with a coding agent

Rules for any coding agent or harness in this repository. Role playbooks for building a MuSDK app
live in [agent_instructions/](agent_instructions/README.md).

- Read [docs/architecture.md](docs/architecture.md) and [CONTRIBUTING.md](CONTRIBUTING.md) first.
- Make the smallest change that fully solves the task, and add a test for new behavior.
- Run `uv run pytest -q` and `uv run ruff check .` before you say a change is done.
- Never open, list, quote, train on or tune on anything under a `heldout/` folder.
- No model weights, checkpoints, generated data or secrets in git.
- No em dashes or en dashes in prose, comments or commit messages.
- Do not push, merge, tag, publish or delete branches unless the maintainer asks you to.
