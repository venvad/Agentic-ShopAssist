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

## M1

**Repositories arrive with the milestone that uses them.** M1 builds `catalog` (upsert, `get_many`, `list_asins`) and `inventory` (seeding only), which ingestion needs. Carts and reservations come in M4, users, threads and rate limits in M5. Migration `0001_initial` still creates the full §6.2 schema now.

**Compose Postgres switches to a `postgres` superuser.** It runs `migrations/bootstrap.sql` from `/docker-entrypoint-initdb.d` once, on an empty volume (this supersedes the M0 note above). An existing local volume from M0 must be recreated: `docker compose down -v`. The integration tests run the same file through psycopg as the container's superuser.

**Local-only role passwords in `bootstrap.sql`.** `migrator`/`migrator` and `app`/`app` match the default DSNs. In prod, set real passwords with `ALTER ROLE` right after running the script. On RDS, `rds_superuser` isn't a true superuser, so it needs `GRANT migrator TO <admin user>` before `CREATE SCHEMA ... AUTHORIZATION migrator`. Both steps go in `docs/ops.md` (M8).

**Migrations read `DB__MIGRATOR_DSN` through `Settings` and connect with psycopg.** `migrations/env.py` builds `Settings()`; callers such as the tests pass a DSN in `Config.attributes["dsn"]` instead. SQLAlchemy gets a `creator` that calls `psycopg.connect(dsn)`, so any DSN the app accepts (`postgresql://`, `postgres://`, key=value) also works for migrations, with no URL rewriting.

**Provider API keys are checked where they're used, not when `Settings` loads.** Spec §5 says the keys are "required unless `LLM__FAKE=true`". Enforcing that in `Settings` validation made migrations, `shopassist alias`, `seed-inventory` and `ingest --catalog-only` demand OpenAI, Anthropic and Cohere keys they never use. `Settings.require_api_keys(...)` raises `MissingApiKeyError` instead: `create_app` requires all three at startup (the chat path uses every provider), and `shopassist ingest` requires only `OPENAI_API_KEY`, before connecting to anything. `LLM__FAKE=true` still skips both checks, and the server still fails fast at startup.

**The offline fakes live in `src/`, not `tests/fakes/`.** `FakeEmbedder` (`retrieval/embedder.py`) and `FakeSparseEncoder` (`retrieval/sparse.py`) are selected by `LLM__FAKE=true` at runtime: by `make seed` and by the compose API, whose image doesn't contain `tests/`. Both tokenize the same way (lowercased `[a-z0-9]+` runs) and hash tokens with SHA-256, never the per-process-randomized `hash()`. Scripted vectors for exact queries arrive with the search tests in M2.

**Embeddings use the OpenAI SDK directly.** LiteLLM arrives in M3 for chat; ingestion needs a single provider call. Retries are the SDK's own (`max_retries=3`, exponential backoff) instead of a hand-written loop. Batches of 100 run one after another; within a batch the dense and BM25 vectors are computed concurrently. The fastembed BM25 model downloads on the first real run; pre-fetching it into the image is part of the M8 Dockerfile work.

**Qdrant collection layout lives in `infra/qdrant.py`.** Collection creation, payload indexes, point building and aliases sit next to the client factory, because only ingestion writes to Qdrant. `retrieval` may not import `infra` (§3), so M2's hybrid search will repeat the two vector names (`dense`, `bm25`); the M2 integration test that searches ingested points catches any drift.

**Aliases move together.** `shopassist alias` and the first `ingest` create or move the products and reviews aliases in one `update_collection_aliases` request, so searches never see one alias missing or the two on different versions. `ensure_collection` re-applies the payload indexes on every run (index creation is idempotent), so a run that failed right after creating a collection is repaired by re-running it.

**CLI commands open only the clients they use**: `alias` only Qdrant, `seed-inventory` and `--catalog-only` only Postgres. Bad input (a version below 1) is a usage error; a missing input file, missing collection or missing API key prints one `error:` line and exits 1.

**Collection names come from the aliases.** Version N of alias `products` is `products_vN` (`{alias}_v{N}`), so a different alias setting (for example a dedicated eval index) gets its own versioned collections without another setting.

**Payload details.** `price` and `category` are omitted rather than null when missing, so a `price <= max` filter excludes unpriced products. Product payloads also carry `avg_rating` (§6.4). Payload indexes are created only where the field exists: `asin`, `category` and `price` on products, `asin` on reviews.

**Row validation is strict pydantic.** A field of the wrong type rejects the row instead of being coerced. A rejection reason is `<pydantic error type>:<field>` (for example `missing:title`, `greater_than_equal:price`), plus `json_invalid` and `not_in_products_file`. The report counts product and review rejections separately. Reviews of a rejected or missing product are counted as `reviews.dropped_no_product`.

**Numbers are range-checked to fit their columns.** One out-of-range row would otherwise abort the whole catalog upsert. `price` must be at least 0.01 (so it can't round to 0 and fail the `CHECK`) and below 100,000,000 (`numeric(10,2)`); `average_rating` and review `rating` must be within 0–5 and 1–5; `rating_number` can't be negative. `Infinity` and `NaN`, which `json.loads` accepts, are rejected (`finite_number:<field>`). Prices are rounded to cents before hashing, so `20` and `20.0` produce the same `content_hash`.

**Reviews with no title and no text are rejected** (`blank_review`): they would be embedded as blank lines.

**`content_hash` input.** Fields are joined with the ASCII unit separator (`\x1f`) so neighbouring fields can't run together: products hash `title`, features joined with `"; "`, description and price; reviews hash rating, title and text. The input file's `description` list is joined with newlines and stored as one text column.

**Report estimates.** Vector memory is `points × 1536` bytes per collection (int8-quantized dense vectors held in RAM; originals on disk). Cost is embedded characters ÷ 4 × $0.02 per million tokens (`text-embedding-3-small` list price).

**The CLI prints its report as one JSON line on stdout**, after the structlog JSON lines, so `shopassist ingest ... | tail -1 | jq` reads it.

**Inventory seeding is its own command, `shopassist seed-inventory`.** Stock rows reference `catalog.products`, so seeding runs after ingestion: `make seed` = migrate → ingest fixtures → seed inventory. Seeding inserts only missing rows (`ON CONFLICT DO NOTHING`); it never resets stock that changed since.

**`make test` includes the testcontainers integration tests**, so `make check` needs Docker running (the CI `test` job has it). `make test-integration` runs just that subset. `tests/` is a package so integration tests can share helpers from their `conftest.py`.

**Real data lives in a top-level `data/` folder**, the default `DATA__PRODUCTS_PATH` / `DATA__REVIEWS_PATH`. `.gitignore` ignores a `data/` folder at any depth, and `.dockerignore` now does too (`**/data`): its old top-level `data` entry let a `src/shopassist/data/` folder be copied into the image by `COPY src`. Every `.env` variant except `.env.example` is ignored by both.
