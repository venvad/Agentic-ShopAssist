# shopping-assistant

A multi-agent shopping assistant over an Amazon Electronics catalog: a coordinator agent delegates to product Q&A, cart and inventory agents, with hybrid retrieval, human approval for cart and stock changes, and evals in CI.

The build spec is in [`docs/spec.md`](docs/spec.md); it is implemented milestone by milestone (§17).

## Status

- **M0 (skeleton):** settings, structured logging, app factory, health checks, local stack, CI lint and test jobs, plus an advisory security job.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv python install 3.14
uv sync
make check   # lint, type check, import contracts, tests
make audit   # dependency vulnerability audit (advisory until M8)
make dev     # Postgres, Qdrant and the API on http://localhost:8000
```

Then `curl localhost:8000/health/live` and `curl localhost:8000/health/ready`. If those ports are taken, set `API_HOST_PORT`, `QDRANT_HOST_PORT` or `POSTGRES_HOST_PORT` (for example `API_HOST_PORT=8010 make dev`).

Configuration is read from environment variables (or `.env`); every variable is listed in [`.env.example`](.env.example). Local runs default to offline mode (`LLM__FAKE=true`), so no API keys are needed.
