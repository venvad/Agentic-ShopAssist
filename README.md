# shopping-assistant

A multi-agent shopping assistant over an Amazon Electronics catalog: a coordinator agent delegates to product Q&A, cart and inventory agents, with hybrid retrieval, human approval for cart and stock changes, and evals in CI.

The build spec is in [`docs/spec.md`](docs/spec.md); it is implemented milestone by milestone (§17).

## Status

- **M0 (skeleton):** settings, structured logging, app factory, health checks, local stack, CI lint and test jobs, plus an advisory security job.
- **M1 (data layer):** role bootstrap and migrations, catalog and inventory repositories, dense and sparse encoders (OpenAI and fastembed BM25, with offline fakes), the `shopassist` ingestion CLI, the deterministic inventory seed and synthetic fixtures.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv python install 3.14
uv sync
make check   # lint, type check, import contracts, tests (integration tests need Docker)
make audit   # dependency vulnerability audit (advisory until M8)
make dev     # Postgres, Qdrant and the API on http://localhost:8000
```

Then `curl localhost:8000/health/live` and `curl localhost:8000/health/ready`. With the stack running, `make seed` applies the migrations, loads the synthetic fixtures offline and seeds warehouse stock. If you ran the M0 stack before, recreate its database volume first (`docker compose down -v`): M1 changes how Postgres is bootstrapped. If those ports are taken, set `API_HOST_PORT`, `QDRANT_HOST_PORT` or `POSTGRES_HOST_PORT` (for example `API_HOST_PORT=8010 make dev`).

Configuration is read from environment variables (or `.env`); every variable is listed in [`.env.example`](.env.example). Local runs default to offline mode (`LLM__FAKE=true`), so no API keys are needed.

## Ingesting data

The catalog comes from the Amazon Reviews 2023 Electronics files, which you supply as `data/products.jsonl` and `data/reviews.jsonl` (the defaults; they're never committed or copied into images). The products are the distinct `parent_asin` values in the reviews file.

```bash
make migrate
uv run shopassist ingest --version 1 --products PATH --reviews PATH   # or set DATA__*_PATH and run `make ingest`
uv run shopassist seed-inventory
uv run shopassist alias --version 2   # after ingesting and evaluating a new version
```

Real ingestion needs only `OPENAI_API_KEY`; migrations, `alias` and `seed-inventory` need no model keys. With `LLM__FAKE=true` the same commands run offline with deterministic fake embeddings. Each command prints a one-line JSON report.
