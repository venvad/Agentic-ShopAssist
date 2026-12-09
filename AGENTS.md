# Working rules for coding agents

Architectural decisions live in [`docs/decisions.md`](docs/decisions.md) and planned post-v1 work in [`docs/backlog.md`](docs/backlog.md) (the original M0–M9 build spec is archived at [`docs/archive/spec.md`](docs/archive/spec.md)).

## Scope
- Build only what the task asks for (or, for planned work, the items in `docs/backlog.md`). No extra features, flags or "future-proofing".
- Record non-obvious architectural tradeoffs in `docs/decisions.md`.
- Run `make check` before calling a change done. All tests run offline, with no API keys.

## Code
- Respect the layer import rules in `pyproject.toml` (`[tool.importlinter]`); `lint-imports` enforces them.
- No new abstraction (class, `Protocol`, factory) unless there are two real implementations or a test fake needs it. Prefer a plain function.
- Rule of three: duplicate code twice before extracting a helper.
- No `utils.py`, `helpers.py`, `common.py`, `misc.py`, `base.py`, no `abc.ABC`, no inheritance deeper than one level.
- No `try/except` unless the error is handled meaningfully; never catch, log and carry on.
- Comments explain *why*, never *what*. Docstrings don't restate the function name.
- No new dependency without a one-line reason in the PR description.
- No side effects at import time: clients are created in the FastAPI lifespan, env vars are read only in `config.py`.

## Changes
- One change per branch and pull request; keep pull requests reviewable.
- Commit messages follow Conventional Commits (`feat:`, `fix:`, `test:`, `docs:`, `chore:`).
- Never commit secrets or real dataset content (`data/`, eval snapshots); see `.gitignore`.
