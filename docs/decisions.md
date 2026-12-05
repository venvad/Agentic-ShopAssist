# Decisions

Choices made where `docs/spec.md` is silent or where implementation details needed pinning. Newest last.

## M0

**App factory instead of a module-level `app`.** The server runs `uvicorn shopassist.main:create_app --factory`. Settings are then read when the server starts, not when `shopassist.main` is imported, which keeps imports free of side effects (spec §3) and lets tests build an app from explicit `Settings`. This replaces the `shopassist.main:app` target in the spec's Docker command.

**Readiness checks are plain callables on `app.state`.** The composition root registers `{"postgres": ..., "qdrant": ...}` as zero-argument async callables. The health route runs them with a 500 ms timeout each and never imports `infra`, so the `api` → `infra` import ban holds without adding a `Protocol`.

**The pool opens without waiting.** `create_pool` calls `pool.open(wait=False)`, so the API starts while Postgres is still coming up and `/health/ready` reports the outage instead of the process crashing.

**Local compose runs offline by default.** `compose.yaml` sets `LLM__FAKE=true` unless overridden, so `make dev` works with no API keys. Set `LLM__FAKE=false` (and the keys) in the shell or `.env` to use real providers.

**Compose Postgres uses `app` as its superuser until M1.** M0 has no schema yet. M1 adds `migrations/bootstrap.sql`, switches the container to a separate superuser that runs it, and creates the `migrator` and `app` roles properly (spec §6.2). Recreate the volume then (`docker compose down -v`).

**No `ui` service in compose until M5.** The UI is built in M5; adding an empty service now would be speculative.

**Import contracts grow with the code.** `pyproject.toml` holds contracts only for packages that exist (`config`, `observability`, `api`, `infra`). Each milestone adds the rules from spec §3 for the packages it creates.

**Python 3.14.** The project pins `requires-python = ">=3.14,<3.15"` (the spec originally said 3.12, carried over from the bootcamp). 3.14 is the actively supported release; every planned dependency through M10 was checked to have wheels for Linux x86_64 (CI, ECS) and macOS arm64. Local macOS development needs macOS 14 or later, because current `onnxruntime` (used by `fastembed`) no longer ships macOS 13 wheels. `uv python install 3.14` provides the interpreter without touching the system Python.

**Pinned images.** `postgres:16-alpine` and `qdrant/qdrant:v1.20.0` (same minor version as `qdrant-client`, which warns when they drift apart). The Qdrant image has no shell tools for a health check, so the API waits only for it to start and `/health/ready` reports whether it answers.

**Host ports are configurable.** `compose.yaml` publishes `${POSTGRES_HOST_PORT:-5432}`, `${QDRANT_HOST_PORT:-6333}` and `${API_HOST_PORT:-8000}`, so the stack can run next to other local services that already use the defaults (for example `API_HOST_PORT=8010 make dev`).

**JSON-only logs.** The container runs uvicorn with `--no-access-log`; `RequestContextMiddleware` writes the access log as a structured event that carries the request ID.

**The `security` CI job ships in M0.** The spec lists it among the required checks but assigned it to no milestone. `make audit` runs `pip-audit` on every package in `uv.lock` (runtime and dev, since dev tools also run in CI). CI then builds the API image and scans it with Trivy for vulnerabilities and leaked secrets, failing on HIGH or CRITICAL findings that have a fix available (`ignore-unfixed`, because unfixed CVEs in the Debian base image can't be acted on). The Trivy action is pinned to a commit SHA rather than a tag. The runtime image applies Debian security updates at build time and removes pip from the system Python (the first local scan flagged OpenSSL, zstd and pip's vendored `urllib3`, `msgpack` and `setuptools`; the app's own `.venv` was clean). `make image` builds with `--pull` so local scans match CI. The `terraform` job arrives with the stack in M8 and `evals-smoke` in M7; add each to the ruleset's required checks only after it has run once.

**The security job is advisory until M8.** Nothing is deployed before M8, and a newly published CVE shouldn't block feature PRs. Both scan steps use `continue-on-error`, so findings appear as a failed step and an annotation while the job stays green; `security` is not a required check and `make audit` is not part of `make check`. At M8, when the image ships, remove the two `continue-on-error` lines, add `audit` back to `make check`, and make `security` required in the ruleset.
