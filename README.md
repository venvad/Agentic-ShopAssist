# shopping-assistant

A multi-agent shopping assistant over an Amazon Electronics catalog: a coordinator agent delegates to product Q&A, cart and inventory agents, with hybrid retrieval, human approval for cart and stock changes, and evals in CI.

The build spec is in [`docs/spec.md`](docs/spec.md); it is implemented milestone by milestone (§17).

## Status

- **M0 (skeleton):** settings, structured logging, app factory, health checks, local stack, CI lint and test jobs, plus an advisory security job.
- **M1 (data layer):** role bootstrap and migrations, catalog and inventory repositories, dense and sparse encoders (OpenAI and fastembed BM25, with offline fakes), the `shopassist` ingestion CLI, the deterministic inventory seed and synthetic fixtures.
- **M2 (retrieval):** hybrid search in Qdrant (dense and BM25 combined with Reciprocal Rank Fusion), Cohere reranking that falls back to the fused order on timeout or error, a query-embedding cache, `CatalogService`, and the retrieval eval with its synthetic seed dataset.
- **M3 (LLM gateway & worker):** LiteLLM router (`OpenAI → Anthropic` fallbacks per cost tier, prompt caching), `ScriptedChatModel`, tool registry, reusable worker subgraph builder, `qna` agent spec, and the `tool_calls` eval.
- **M4 (coordinator & approvals):** the coordinator, `cart` and `inventory` agents, the approval gate, turn budgets, the Postgres checkpointer, transactional reservations, and the `routing` eval.
- **M5 (API & UI):** sign-in with JWTs, threads with a one-run lease and per-user turn limits, problem+json errors, the SSE stream (progress, approvals, answer) from `AgentRunner`, and the Streamlit UI.
- **M6 (guardrails):** an output guard that turns product IDs in answers into product names, and adversarial routing rows (prompt injection, off-topic) with their own gate.
- **M7 (observability & evals):** CloudWatch metrics as EMF lines, LangSmith tracing and shopper feedback, an LLM judge for faithfulness and declines, eval gates, LangSmith experiments and the `evals-smoke` CI job.
- **M8 (deployment):** hardened images (migrations and the BM25 model built in), a flat Terraform stack for AWS (ECS Fargate behind an HTTPS ALB, RDS, Service Connect, GitHub OIDC), a blocking security job, Terraform checks in CI, the deploy workflow, and the runbook in [`docs/ops.md`](docs/ops.md).

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv python install 3.14
uv sync
make check   # lint, type check, import contracts, tests (integration tests need Docker)
make audit   # dependency vulnerability audit (a required CI check)
make dev     # Postgres, Qdrant, the API on http://localhost:8000 and the UI on http://localhost:8501
```

Then `curl localhost:8000/health/live` and `curl localhost:8000/health/ready`. With the stack running, `make seed` applies the migrations, loads the synthetic fixtures offline and seeds warehouse stock. If you ran the M0 stack before, recreate its database volume first (`docker compose down -v`): M1 changes how Postgres is bootstrapped. If those ports are taken, set `API_HOST_PORT`, `UI_HOST_PORT`, `QDRANT_HOST_PORT` or `POSTGRES_HOST_PORT` (for example `API_HOST_PORT=8010 make dev`).

Open http://localhost:8501 and sign in with any username (3–32 characters of `a-z`, `0-9`, `_`, `-`), a password of 8 or more characters and the access code (`AUTH__ACCESS_CODE`, `local-access` by default). The first sign-in registers the username. Offline (`LLM__FAKE=true`, the default) every message gets a fixed notice instead of an answer. To chat with the agents, set `LLM__FAKE=false` and the three API keys, and index the catalog with real embeddings (`make seed` uses fake ones). `make token USER=alice` prints a bearer token for calling the API directly.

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

## Evals

Datasets and cards live in [`evals/datasets/`](evals/datasets/):
- `retrieval.jsonl`: 150 synthetic search queries.
- `routing.jsonl`: 86 conversations, 21 of them adversarial (prompt injection, off-topic).
- `tool_calls.jsonl`: 81 tasks across `qna`, `cart` and `inventory`.
- `generation.jsonl`: 100 synthetic shopper questions, each about one product.
- Frozen held-out sets for `routing` (60) and `tool_calls` (45).

An LLM judge (`EVALS__JUDGE_MODEL`, a model the app itself doesn't call) grades what no rule can: whether the replies to adversarial rows decline, and how many of an answer's claims the search results support (faithfulness). With products ingested:

```bash
make evals-full    # every suite on all rows: retrieval modes + rerank latency, routing, tool_calls per agent, generation
make evals-smoke   # the first rows of every suite (all routing rows)
uv run python -m evals.cli run --suite-filter retrieval --collection-version 2   # score products_v2 before moving the alias
uv run python -m evals.cli run --suite-filter routing                            # score coordinator routing only (no DB/Qdrant needed)
uv run python -m evals.cli run --suite-filter tool_calls                         # score first-step tool choice only (no DB/Qdrant needed)
uv run python -m evals.cli run --suite-filter generation                         # whole-app answers, checked by the judge
uv run python -m evals.cli generate-seed --rows 150                              # redraft retrieval.jsonl with EVALS__SEED_MODEL
uv run python -m evals.cli generate-seed --kind generation                       # redraft generation.jsonl
```

Every run writes `evals/out/summary.md` and exits 1 if a metric falls below its minimum in [`evals/thresholds.yaml`](evals/thresholds.yaml). Faithfulness is reported but not gated. With `LANGSMITH_API_KEY` set, each model suite is also uploaded as a LangSmith experiment. The `evals-smoke` CI job runs the routing and tool_calls smoke suites on pull requests that change the agents, the LLM gateway or the evals.

Real runs need `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` (also the judge's key), and `COHERE_API_KEY`. With `LLM__FAKE=true`, retrieval runs offline (`hybrid_rerank` equals `hybrid`) and the model suites are skipped. Measured results, including cost and latency per turn, are in [`docs/decisions.md`](docs/decisions.md) (M2–M7).
