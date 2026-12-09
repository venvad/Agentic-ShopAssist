# Shopping Assistant: Implementation Spec (final)

This is the authoritative build spec. It says **what to build**, precisely enough to implement without follow-up questions. Design decisions and their rationale are recorded in `docs/decisions.md`.

---

## 0. Instructions for the implementing agent

1. Implement the **Core v1** milestones **M0 → M9 in order** (§17), then the v1.1 items (§0.1), then the optional M10. Don't start a milestone until the previous one's acceptance checks pass.
2. **MUST** means required. Don't add features, services, files or abstractions that aren't listed (YAGNI). Where something is unspecified, choose the simplest option that meets the stated contracts, and record it in `docs/decisions.md`.
3. All unit, architecture, graph, integration and API tests MUST pass **with no network and no API keys** (use fakes and testcontainers). Only `evals` and the opt-in `contract` tests call paid APIs.
4. You can't create cloud accounts, apply Terraform, or set real secrets. Write the code and config, run `terraform validate`, and document the manual commands in `docs/ops.md`.
5. Don't invent evaluation results. Seed eval datasets you generate MUST be marked `"source": "synthetic"` in their dataset card and listed as needing human review.
6. Keep the layers (§3) and anti-slop rules (§15). Run `make check` (lint + types + import contracts + tests) before finishing each milestone.


### 0.1 Scope: Core v1 and Later (v1.1)
Build **Core v1** first: milestones M0–M9 with the v1 behavior below. Items tagged **[Later]** in this spec are **not built in v1**. Where a section describes a [Later] item, build the "v1 instead" behavior from this table. Tests and acceptance checks that exercise a [Later] item are written together with that item in v1.1, not in v1. No resume claim depends on a [Later] item.

| [Later] item | v1 instead | Tests deferred with it |
|---|---|---|
| **L1. Token streaming:** `answer.delta`, `answer.retracted`, `PreambleGuard`, `StreamingRedactor` (§10.4, §10.7, §10.9, §11) | `EventTranslator` emits `turn.started`, `agent.step`, `tool.call`, `approval.required`, `answer.completed`, `error` and `heartbeat` only. `OutputGuard` runs once on the final answer. The UI shows a progress line, then renders the answer when `answer.completed` arrives. The coordinator prompt rule "no text before a `Delegate` call" still applies. | `StreamingRedactor` unit tests; preamble buffer/retraction graph tests |
| **L2. Per-IP login limiting:** `TRUSTED_PROXY_CIDRS`, `X-Forwarded-For` parsing, UI header forwarding (§5, §11) | `/v1/auth/token` is limited per `username` only (10 attempts/min, same in-memory LRU). The setting, header parsing and forwarding aren't built. | trusted-proxy IP extraction unit test; per-IP limiter tests |
| **L3. Ingestion change detection** against the target collection (§7 steps 3–4) | A run embeds every accepted row for `--version N` and upserts by deterministic point ID, so re-runs never create duplicates (they re-embed, which costs pennies at this size). `catalog.products` upserts still skip unchanged `content_hash`. | "re-run embeds 0 rows"; per-point hash comparison tests |
| **L4. Judge calibration gate:** `calibrate-judge`, `judge_calibration.jsonl`, κ ≥ 0.65 (§13) | Faithfulness and answer relevancy are **reported** in `summary.md` but don't gate PRs. The judge is still pinned (`EVALS__JUDGE_MODEL`). | calibration checks |
| **L5. Nightly and forced-fallback evals:** `nightly-evals.yaml`, routing/tool_calls runs with the fallback group forced (§13, §16) | PR smoke only. `run --suite full` exists and is run by hand before closing a milestone. | nightly workflow; forced-fallback runs |
| **L6. Full metrics and alarms set** (§12, `observability.tf`) | Metrics: `turn.duration_ms`, `turn.outcome`, `llm.cost_usd`, `llm.fallback`. Alarms: 5xx > 2% and daily LLM cost over budget. | — |
| **L7. k6 load test** (§14 Load, M9) | M9 delivers the cost-per-turn report only. | load test |
| **L8. ECS autoscaling** (`ecs.tf`) | Fixed `var.desired_count`. | — |
| **L9. UI sign-in that survives a reload:** keep the token in a cookie (§16) | The token lives only in `st.session_state`, so every page reload asks for username, password and access code again (the thread, its history and any pending approval come back from `?thread=`). Streamlit can't set cookies by itself, so this needs a small cookie component: a new dependency. Found in the post-M5 review (2026-12-06); worth doing if reloads are frequent, not urgent. | reload keeps the shopper signed in; sign-out and a `401` clear the cookie |

M10 (MCP/A2A) stays optional and comes after v1.1.
---

## 1. Product

A chat assistant for an Amazon Electronics catalog (1,000 products and their reviews). Users sign in and chat. A **coordinator agent** delegates to three **worker agents**:
- **qna**: answers product questions with hybrid search and cites the products it used
- **cart**: reads, adds to and removes from the user's cart; adding needs user approval
- **inventory**: checks warehouse stock and reserves items; reserving needs user approval

Responses stream over SSE: progress events, then a final payload with the answer, product cards and the cart (token streaming is **[Later: L1]**). Users can rate answers. Everything is traced, evaluated in CI, and deployed to AWS ECS Fargate with Terraform.

**Out of scope:** checkout/payments, admin UI, external identity providers (Cognito/OIDC; the `TokenVerifier` port keeps this addable later), deploying the MCP/A2A adapters as public services (they're built and tested locally, §16.1), Redis, semantic cache, LiteLLM proxy, staging environment, child Terraform modules, AWS WAF, CloudWatch dashboards, Kubernetes, fine-tuning.

---

## 2. Tech stack (fixed)

| Concern | Choice |
|---|---|
| Language / packaging | Python 3.14 (local macOS development needs macOS 14+ for `onnxruntime` wheels), `uv` (a single project with one root `pyproject.toml`), `uv.lock` committed |
| API | FastAPI, uvicorn |
| Agents | `langgraph>=1.0`, `langchain-core`, `langgraph-checkpoint-postgres` (`AsyncPostgresSaver`) |
| LLM access | `litellm` Router via `langchain-litellm` `ChatLiteLLMRouter`; models in three cost tiers: Tier 1 GPT-6 Luna → Claude Haiku 5.5 (all live calls); Tier 2 GPT-6 Sol → Claude Sonnet 5.5 (per-agent escalation only); Tier 3 Claude Opus 5.5 judge / GPT-6 Sol seed data (offline evals only); OpenAI and Anthropic only |
| Embeddings | OpenAI `text-embedding-3-small` (1536-d) |
| Sparse vectors | `fastembed` `SparseTextEmbedding("Qdrant/bm25")`, **computed in the client** so local and cloud Qdrant behave the same |
| Vector DB | Qdrant (local container in dev, Qdrant Cloud in prod), `AsyncQdrantClient` |
| Reranker | Cohere `rerank-v4.0-pro` (config; same model as the bootcamp) |
| Database | PostgreSQL 16, `psycopg[binary,pool]>=3.2` (`AsyncConnectionPool`), raw SQL repositories, Alembic (SQL-only migrations) |
| Validation / config | pydantic v2, pydantic-settings |
| Auth | App-issued HS256 JWTs (`pyjwt`) + per-user Argon2 password hashes (`argon2-cffi`) gated by a shared invite access code; no external identity provider in v1 |
| Observability | `structlog` (JSON), LangSmith tracing, CloudWatch metrics as EMF JSON lines written to stdout by `observability/metrics.py` (no `aws-embedded-metrics` library and no CloudWatch agent sidecar) |
| Evals | LangSmith datasets/experiments, `ragas` (faithfulness, answer relevancy), custom IR metrics |
| Interop (M10) | `fastmcp` (MCP server), `a2a-sdk` (A2A server) |
| Tests | pytest, pytest-asyncio, pytest-cov, testcontainers (postgres, qdrant), httpx, asgi-lifespan; k6 for load **[Later: L7]** |
| Quality | ruff (lint + format + complexity), mypy `--strict` (on `src/`), import-linter, pre-commit, pip-audit, Trivy |
| UI | Streamlit (thin client) |
| Infra | Docker (multi-stage, non-root), Terraform (AWS, single flat root stack), GitHub Actions with OIDC |

---

## 3. Architecture rules

```
api ──► agents ──► services ──► domain ◄── infra
           composition root: src/shopassist/main.py (lifespan) wires infra into ports
```

- Allowed imports, enforced with import-linter contracts in `pyproject.toml`: `domain` → standard library and pydantic only; `services` → `domain`; `agents` → `domain`, `services`, `llm`, `observability` (never `infra`, `retrieval`, `api`, `ingestion`, `interop`); `llm`, `retrieval`, `infra` → `domain`, `observability`, `config` (never `agents` or `api`); `api` → `agents`, `services`, `domain`, `observability`; `ingestion` → `domain`, `services`, `retrieval`, `infra`, `config`, `observability`; `interop` → `main` (for `build_dependencies`), `api.auth`, `services`, `agents`, `domain`, `config`, `observability`: its two servers are standalone processes, i.e. extra composition roots; nothing imports `interop` or `evals`. Every package except `domain` may import `config` (a leaf: settings types only; env vars are still read only in `config.py`). Only `main.py` (the composition root) may import everything. `infra` and `retrieval` implement `domain.ports`.
- **No side effects at import time:** no module-level clients and no env reads outside `config.py`. Every client (DB pool, Qdrant, Cohere, LLM router, LangSmith, guards) is created **once** in the FastAPI `lifespan`, stored on `app.state`, and closed on shutdown.
- **Async I/O everywhere.** No blocking calls in `async def`; enable ruff `ASYNC`.
- No DI framework: constructor injection plus `build_dependencies(settings, pool, qdrant) -> Deps`.
- One generic worker implementation, configured by `AgentSpec`. Adding an agent = adding a spec.

---

## 4. Repository layout

```
pyproject.toml  uv.lock  alembic.ini  compose.yaml  Makefile  .env.example  .pre-commit-config.yaml  AGENTS.md
docs/{decisions.md, ops.md, perf.md}             # ops.md: command-only deploy, rollback, reindex, secret rotation & log queries
src/shopassist/
  main.py  config.py
  api/      routes/{threads.py, approvals.py, cart.py, feedback.py, health.py}
            schemas.py  events.py  sse.py  auth.py  rate_limit.py  errors.py  middleware.py  deps.py
  domain/   models.py  errors.py  ports.py
  services/ catalog_service.py  cart_service.py  inventory_service.py  thread_service.py  feedback_service.py
  agents/   state.py  specs.py  coordinator.py  worker.py  approval.py  guardrails.py  graph.py  runner.py
            tools/{registry.py, catalog_tools.py, cart_tools.py, inventory_tools.py}
            prompts/{coordinator.v4.jinja, qna.v3.jinja, cart.v1.jinja, inventory.v1.jinja}
  retrieval/ embedder.py  sparse.py  hybrid.py  rerank.py
  llm/      gateway.py  router.yaml
  infra/    db.py  qdrant.py  langsmith.py  repositories/{catalog.py, carts.py, inventory.py, threads.py, users.py, rate_limits.py}
  observability/ logging.py  metrics.py
  ingestion/ cli.py  loaders.py  pipeline.py  seed_inventory.py
  interop/  mcp_server.py  a2a_server.py           # M10, optional entrypoints, off the hot path
migrations/                       # bootstrap.sql (roles, schemas, grants; run as superuser) + alembic env + versions (SQL via op.execute)
evals/{cli.py, thresholds.yaml, datasets/, evaluators/{retrieval.py, routing.py, tool_calls.py, generation.py}}
tests/{unit, graph, integration, api, contract, load}/   tests/fakes/{llm.py, ports.py}
ui/app.py                         # imports shopassist.api.events for the event models
docker/{api.Dockerfile, ui.Dockerfile}
deploy/ecs/{api-task.json, ui-task.json}       # templates rendered in CI
infra/terraform/{versions.tf, variables.tf, outputs.tf, network.tf, data.tf, ecs.tf, alb.tf, iam_oidc.tf, observability.tf}
.github/workflows/{pr.yaml, deploy.yaml, nightly-evals.yaml [Later: L5]}
```

---

## 5. Configuration

One nested `Settings` (pydantic-settings, `env_nested_delimiter="__"`), validated at startup; the app fails fast on errors. `.env.example` MUST list every variable.

| Variable | Default | Notes |
|---|---|---|
| `ENV` | `local` | `local` \| `prod` |
| `APP_VERSION` | `dev` | git SHA in images |
| `DB__DSN` | `postgresql://app:app@localhost:5432/shopassist` | app role (the running service) |
| `DB__MIGRATOR_DSN` | `postgresql://migrator:migrator@localhost:5432/shopassist` | `migrator` role, used only by Alembic and the migration task |
| `DB__POOL_MIN` / `DB__POOL_MAX` | `1` / `8` | the **one** pool per container (`--workers 1`), shared by the repositories and `AsyncPostgresSaver`; at most 8 connections per task, so 4 tasks plus a migration task stay far below `db.t4g.micro`'s connection limit. Pool connections MUST be opened with `autocommit=True` and `row_factory=dict_row` (required by `AsyncPostgresSaver`: `setup()` must commit outside a transaction, and it reads rows as dicts) |
| `QDRANT__URL` / `QDRANT__API_KEY` | `http://localhost:6333` / empty | |
| `QDRANT__PRODUCTS_ALIAS` / `QDRANT__REVIEWS_ALIAS` | `products` / `reviews` | |
| `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `COHERE_API_KEY` | — | required unless `LLM__FAKE=true` |
| `LLM__ROUTER_CONFIG` | `src/shopassist/llm/router.yaml` | |
| `LLM__FAKE` | `false` | `true` = fully offline: `ScriptedChatModel`, a deterministic `FakeEmbedder` (feature hashing: each lowercased token is mapped by `sha256` to a dimension of a 1536-d vector, then L2-normalized, so texts that share words are similar and offline search returns sensible results; tests can register scripted vectors for exact queries, like `ScriptedChatModel`), a deterministic fake sparse encoder (lowercased tokens hashed to sparse indices with term counts, so exact model numbers match), `NoopReranker`, and moderation skipped; used by tests, `make seed` on fixtures, and offline dev |
| `RETRIEVAL__CANDIDATES` / `RETRIEVAL__RERANK_TIMEOUT_MS` | `20` / `2000` | start value; in M2, measure Cohere p95/p99 latency from the deployment region and set the timeout just above p99 (record it in `docs/decisions.md`) |
| `RETRIEVAL__RERANK_REVIEWS` | `false` | reviews are already scoped to 1–5 ASINs and short; keep RRF order by default (toggleable via config) |
| `AUTH__JWT_SECRET` | `change-me-local-only` | HS256 signing key; startup MUST fail if `ENV=prod` and the secret is the default or shorter than 32 bytes |
| `AUTH__ISSUER` / `AUTH__AUDIENCE` | `shopassist` / `shopassist-api` | checked on every token |
| `AUTH__TOKEN_TTL_MIN` | `720` | 12 hours |
| `AUTH__ACCESS_CODE` | `local-access` | shared invite code required by `/v1/auth/token`; Secrets Manager value in prod |
| `TRUSTED_PROXY_CIDRS` | `["127.0.0.1/32"]` | VPC CIDR in prod; `X-Forwarded-For` is trusted only when peer IP matches **[Later: L2, §0.1]**. Leave it out of both `Settings` and `.env.example` until L2, so the parity test holds |
| `UI__API_BASE_URL` | `http://localhost:8000` | `http://api:8000` in compose; Service Connect URL in ECS |
| `CORS__ALLOWED_ORIGINS` | `["http://localhost:8501"]` | never `*` |
| `LIMITS__TURNS_PER_MINUTE` / `LIMITS__TURNS_PER_DAY` | `20` / `300` | per authenticated user |
| `LIMITS__MAX_MESSAGE_CHARS` | `4000` | |
| `AGENT__TURN_TIMEOUT_S` / `AGENT__TURN_TOKEN_BUDGET` | `60` / `40000` | |
| `INGEST__MAX_REVIEWS_PER_PRODUCT` | `200` | review cap per product (most helpful first); re-tune from the ingestion report for a new sample |
| `AGENT__HISTORY_TOKENS` | `8000` | history trimming when calling the LLM |
| `EVALS__JUDGE_MODEL` | `anthropic/claude-opus-5-5` | pinned judge model; MUST NOT be any model in the generation or fallback chain (startup of the eval CLI fails otherwise) |
| `EVALS__SEED_MODEL` | `openai/gpt-6-sol` | run at high reasoning effort; offline only: `generate-seed` and label suggestions for exported traces |
| `LANGSMITH_API_KEY`, `LANGSMITH_PROJECT`, `LANGSMITH_TRACING` | —, `shopassist`, `false` | tracing turns on only when `LANGSMITH_TRACING=true` **and** a key is set; without a key a no-op `FeedbackSink` is used |
| `LOG__LEVEL` | `INFO` | |
| `DATA__PRODUCTS_PATH` / `DATA__REVIEWS_PATH` | `data/products.jsonl` / `data/reviews.jsonl` | ingestion input |

---

## 6. Data

### 6.1 Input files (Amazon Reviews 2023, Electronics; the user supplies them, they aren't committed)
- **Products** (`DATA__PRODUCTS_PATH`), one JSON object per line. Fields used: `parent_asin` (str), `title` (str), `features` (list[str]), `description` (list[str]), `price` (float|null), `average_rating` (float), `rating_number` (int), `images` (list of `{thumb, large, hi_res, variant}`; use the first `large`), `main_category` (str).
- **Reviews** (`DATA__REVIEWS_PATH`). Fields used: `parent_asin`, `asin`, `user_id` (str; used only for the review ID, never stored or embedded), `rating` (float), `title`, `text`, `timestamp` (ms), `verified_purchase` (bool), `helpful_vote` (int, default 0). Review ID = `hashlib.sha1(f"{parent_asin}|{user_id}|{timestamp}".encode(), usedforsecurity=False).hexdigest()` (not a security use; satisfies ruff `S324`).
- Bad rows (missing `parent_asin` or `title`, `price <= 0`, or a field with the wrong type) are rejected with a reason and counted in the ingestion report; they never crash the run.
- **Product set:** the products are the distinct `parent_asin` values in the **reviews** file; their details come from the products file (which may hold many more products). A product in the reviews file but missing from the products file is rejected and reported. The ingestion report prints the final product and review counts.
- **Products without a price** (`price` null) are kept: they're searchable and shown as "price unavailable", but `CartService` refuses to add them with `NotPurchasable` (surfaced to the agent as `ERROR[not_purchasable]`). They have no `price` in the Qdrant payload, so a `max_price` filter naturally excludes them. A product with `price <= 0` is rejected as bad data.
- **Reviews:** keep at most `INGEST__MAX_REVIEWS_PER_PRODUCT` (default 200) per product, choosing the most helpful first (`helpful_vote` desc, then `timestamp` desc), so a few products with thousands of reviews don't dominate the index or its memory. Exact duplicate review rows collapse automatically, because the review ID (and so the Qdrant point ID) is the same; the report counts them.
- `tests/fixtures/{products,reviews}.jsonl` hold 30 **synthetic, made-up** electronics products (including 3 without a price) and about 150 matching made-up reviews (including exact duplicates and one product with more reviews than the cap), plus a few intentionally invalid rows, for tests and `make seed`. They follow the Amazon Reviews 2023 field layout but contain **no copied Amazon rows**; IDs use the `B0` + 8 character shape (for example `B0FIX00001`) so redaction is exercised. Every committed file is therefore safe to publish.
- **Real dataset content is never committed.** `.gitignore` covers `data/`, `evals/inbox/` and any file holding real product or review text. That includes `catalog_snapshot.jsonl` and `judge_calibration.jsonl`, whose rows contain retrieved review text: both live in the private eval-data bucket. Committed eval datasets hold only queries, labels and product IDs.

### 6.2 PostgreSQL (Alembic migration `0001_initial`)

Roles: `migrator` (DDL only; used by Alembic) and `app` (DML on `catalog`, `commerce`, `inventory`, `app`; owns schema `langgraph`, where `AsyncPostgresSaver.setup()` creates its tables in M4). The checkpointer creates **unqualified** table names, so the **DB role-bootstrap init script** (`migrations/bootstrap.sql`, the single file run as superuser/`rds_superuser` by `compose.yaml`, testcontainers, `pr.yaml` and the RDS setup in `docs/ops.md`; never inside the `migrator`-run Alembic migration) MUST run `CREATE SCHEMA langgraph AUTHORIZATION app;` and `ALTER ROLE app SET search_path = langgraph, public;`. The same script creates schemas `catalog`, `commerce`, `inventory` and `app` with `AUTHORIZATION migrator` (so Alembic never needs `CREATE` on the database or on `public`, which Postgres 15+ denies), grants `app` `USAGE` on them, and runs `ALTER DEFAULT PRIVILEGES FOR ROLE migrator IN SCHEMA catalog, commerce, inventory, app GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO app` (plus `USAGE` on sequences). Alembic stores its version table in schema `app` (`version_table_schema="app"`), not `public`. Without it, Postgres's default `"$user", public` would resolve to the `app` schema (same name as the role), where `app` can't create tables. Every other query in the codebase is schema-qualified, so the role's search path affects only the checkpointer. One role for the running service means one connection pool; `migrator` keeps the app unable to change table definitions.

```sql
-- Schemas are created by migrations/bootstrap.sql (above), never here: migrator has no CREATE on the database.

CREATE TABLE catalog.products (
  asin text PRIMARY KEY, title text NOT NULL, features text[] NOT NULL DEFAULT '{}', description text, category text,
  price numeric(10,2) CHECK (price > 0), currency char(3) NOT NULL DEFAULT 'USD',   -- NULL = not purchasable
  image_url text, avg_rating numeric(3,2), rating_count integer,
  content_hash text NOT NULL, updated_at timestamptz NOT NULL DEFAULT now());

CREATE TABLE app.users (
  username text PRIMARY KEY CHECK (username ~ '^[a-z0-9_-]{3,32}$'),
  password_hash text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now());

CREATE TABLE app.threads (
  id uuid PRIMARY KEY, user_id text NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(), last_active_at timestamptz NOT NULL DEFAULT now(),
  run_lease_until timestamptz, run_lease_owner uuid);         -- fenced lease: one active run per thread
CREATE INDEX threads_user ON app.threads (user_id, last_active_at DESC);

CREATE TABLE app.rate_limits (                              -- one row per (user, limit): bounded, no pruning
  bucket_key text PRIMARY KEY,                               -- e.g. 'user:{sub}:minute', 'user:{sub}:day'
  window_start timestamptz NOT NULL, count integer NOT NULL);

CREATE TABLE commerce.carts (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(), user_id text NOT NULL,
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active','checked_out')),
  created_at timestamptz NOT NULL DEFAULT now());
CREATE UNIQUE INDEX one_active_cart ON commerce.carts (user_id) WHERE status = 'active';

CREATE TABLE commerce.cart_items (
  cart_id uuid REFERENCES commerce.carts(id) ON DELETE CASCADE,
  asin text REFERENCES catalog.products(asin),
  quantity integer NOT NULL CHECK (quantity BETWEEN 1 AND 20),
  unit_price numeric(10,2) NOT NULL,                          -- from the catalog, never from the LLM
  added_at timestamptz NOT NULL DEFAULT now(),
  PRIMARY KEY (cart_id, asin));

CREATE TABLE inventory.warehouses (id text PRIMARY KEY, name text NOT NULL, location text);

CREATE TABLE inventory.stock (
  warehouse_id text REFERENCES inventory.warehouses(id),
  asin text REFERENCES catalog.products(asin),
  on_hand integer NOT NULL CHECK (on_hand >= 0),
  PRIMARY KEY (warehouse_id, asin));

CREATE TABLE inventory.reservations (
  id uuid PRIMARY KEY DEFAULT gen_random_uuid(), user_id text NOT NULL,
  warehouse_id text NOT NULL, asin text NOT NULL, quantity integer NOT NULL CHECK (quantity > 0),
  status text NOT NULL DEFAULT 'active' CHECK (status IN ('active','released','fulfilled')),
  idempotency_key text NOT NULL, expires_at timestamptz NOT NULL,
  created_at timestamptz NOT NULL DEFAULT now(),
  FOREIGN KEY (warehouse_id, asin) REFERENCES inventory.stock (warehouse_id, asin),
  UNIQUE (idempotency_key, warehouse_id, asin));
CREATE INDEX active_res ON inventory.reservations (warehouse_id, asin) WHERE status = 'active';
```

**Inventory seed** (`ingestion/seed_inventory.py`): warehouses `wh-east` (Newark), `wh-central` (Chicago), `wh-west` (Reno). Per product and warehouse, `on_hand = random.Random(int.from_bytes(hashlib.sha256(f"{asin}|{warehouse}".encode()).digest()[:8], "big")).randint(0, 25)`, so it's deterministic across processes (Python's built-in `hash()` is randomized per process and MUST NOT be used). The seed is idempotent (`ON CONFLICT DO NOTHING`).

### 6.3 Inventory rules (in `InventoryService` + repository)
- `available = on_hand − SUM(quantity) of reservations WHERE status='active' AND expires_at > now()` (expired reservations stop counting immediately; no cleanup job is needed).
- Reservation TTL is 30 minutes.
- **Allocation policy** (deterministic, in the service): for each line, take from the warehouse with the most available stock (tie-break by `warehouse_id` ASC), then the next, until the quantity is filled.
- **Explicit transactions:** because the pool runs in autocommit mode (§5), every repository method that issues more than one write MUST wrap it in `async with conn.transaction():`. Single statements need no wrapper.
- **`reserve` transaction** (inside `async with conn.transaction():`):
  1. `BEGIN`
  2. Lock **all** stock rows for the requested ASINs in deterministic order: `SELECT warehouse_id, asin, on_hand FROM inventory.stock WHERE asin = ANY($1) ORDER BY asin, warehouse_id FOR UPDATE` (`$1` = sorted unique ASINs). Identical retries request the same ASINs, so they serialize here.
  3. Check idempotency **after** the locks: `SELECT … FROM inventory.reservations WHERE idempotency_key = $2 ORDER BY warehouse_id, asin`. If rows exist for the same `user_id`, `COMMIT` and return them, even if remaining stock is now 0. If they exist for a **different** `user_id`, raise `Conflict` (never return another user's rows).
  4. Query active unexpired reservations for `asin = ANY($1)`, compute `available` per `(warehouse_id, asin)`, and run the greedy allocation policy.
  5. If any line can't be filled, raise `InsufficientStock(asin, requested, available)` and `ROLLBACK`.
  6. `INSERT INTO inventory.reservations …` for all allocated splits (`ON CONFLICT (idempotency_key, warehouse_id, asin) DO NOTHING` as a second safety net) → `COMMIT`. All-or-nothing.
- Idempotency key = `f"{thread_id}:{tool_call_id}"`.

### 6.4 Qdrant
- Collections `products_v{n}` and `reviews_v{n}`. Named vectors: `dense` (1536, cosine) and sparse `bm25` (`modifier=IDF`). Aliases `products` / `reviews` point to the active version. Both collections use **int8 scalar quantization** (originals kept on disk for rescoring) to cut vector memory about 4×. The ingestion report prints point counts and estimated vector memory per collection.
- Payload: products `{asin, category, price, avg_rating, content_hash}` (omit `price` when null); reviews `{asin, rating, review_id, text, content_hash}`. Create payload indexes on `asin` (keyword), `category` (keyword), `price` (float).
- Point ID = `uuid5(NAMESPACE_URL, "product:" + asin)` / `uuid5(NAMESPACE_URL, "review:" + review_id)`.
- Product display data (title, image, price) comes from **Postgres**, not from Qdrant payloads.

---

## 7. Ingestion (`shopassist ingest --version N [--products PATH] [--reviews PATH]`, `shopassist ingest --catalog-only --products PATH`, `shopassist alias --version N`)

`--catalog-only` needs neither `--version` nor `--reviews`: it upserts every valid row from `--products` into `catalog.products` (no review-based product set, no Qdrant). CI evals use it (§16).

1. Load and validate rows (pydantic). Reject bad rows (including `price <= 0`; null `price` is kept as unpurchasable per §6.1) with a reason.
2. Upsert `catalog.products` (only rows whose `content_hash = sha256(title + features + description + str(price or ""))` changed).
3. Ensure `products_v{N}` exists (with the vector config, int8 quantization and payload indexes). Batch-fetch existing `(point_id -> payload.content_hash)` **from `products_v{N}`** (`retrieve(..., with_payload=["content_hash"], with_vectors=False)`). **[The `content_hash` fetch is Later: L3, §0.1; creating the collection is v1]**
4. For points missing from `products_v{N}` or with a different `content_hash` in `products_v{N}`, build the embedding text: `title\n\nfeatures (joined with "; ")\n\ndescription` (truncated to 8,000 characters). **[The missing/changed filter is Later: L3, §0.1; v1 embeds every accepted row]**
5. Embed in batches of 100 (retry 3 times with exponential backoff); compute BM25 sparse vectors in the client; upsert to `products_v{N}` with `content_hash` in payload.
6. Same for reviews (whose `parent_asin` was accepted, capped to `INGEST__MAX_REVIEWS_PER_PRODUCT` most-helpful-first): `content_hash = sha256(rating + title + text)`; compare against existing `content_hash` in `reviews_v{N}` **[Later: L3]**; embedding text = `title\n\ntext` (truncated to 2,000 characters).
7. **Aliases:** if `products` / `reviews` don't exist yet, `ingest` creates them pointing at `v{N}` (so a plain `make seed` works). Switching existing aliases is a separate command, `shopassist alias --version N`, run after the retrieval eval passes against `v{N}`: `make reindex VERSION=N` chains `shopassist ingest --version N` → `shopassist-evals run --suite smoke --suite-filter retrieval --collection-version N` → `shopassist alias --version N`, stopping at the first failure. `ingest` never imports or calls `evals/`.
8. Print a JSON report: read, rejected (by reason), products, reviews kept / capped / duplicate, unpriced products, embedded, skipped, points and estimated vector memory per collection, duration_s, estimated_cost_usd.

Re-running `--version N` with unchanged input MUST embed 0 product rows and 0 review rows; running `--version N+1` populates the new collections in full. `make seed` = migrations + inventory seed + ingestion of the test fixtures. **[Later: L3. v1: re-runs create no duplicate points]**

---

## 8. Retrieval

```
CatalogService.search_products(query, top_k=5, max_price=None)
  → RerankingRetriever(inner=QdrantHybridRetriever, reranker=CohereReranker)
      QdrantHybridRetriever:
        qfilter = Filter(price <= max_price) if max_price else None
        query_points(
          prefetch=[Prefetch(using="dense", query=dense_vec, filter=qfilter, limit=20),
                    Prefetch(using="bm25",  query=sparse_vec, filter=qfilter, limit=20)],
          query=FusionQuery(RRF), limit=20)      # filter MUST be inside each Prefetch, never outer-only
      Reranker: rerank top 20 → top_k. On timeout (`RETRIEVAL__RERANK_TIMEOUT_MS`, default 2,000 ms) or error: keep the RRF order,
                log "rerank.degraded", emit metric [Later: L6]
  → CatalogRepository.get_many(asins)   # ONE SELECT … WHERE asin = ANY($1), preserving reranked order
  → list[ProductHit(product, score)]

CatalogService.search_reviews(query, asins, top_k=5)
  → hybrid search with Filter(asin ∈ asins) inside both Prefetch stages (limit 20) → rerank if RETRIEVAL__RERANK_REVIEWS → top_k

CatalogService.get_many(asins) -> dict[str, Product]
  → CatalogRepository.get_many(asins)   # exposes batch PK lookup to agents/ while keeping infra behind services/ (§3)
```

- Rerank documents: products = title + features + description, truncated to 1,000 characters (description is often empty in this dataset, so features carry most of the text; `features` and `description` come from `catalog.products` in the same batch query); reviews = payload `text`.
- `CachedEmbedder`: in-process LRU (10,000 entries) keyed by the normalized query (lowercase, collapsed whitespace).
- Ports: `ProductSearch`, `ReviewSearch`, `Reranker` (implementations `CohereReranker`, `NoopReranker`), `Embedder`.

---

## 9. LLM gateway

`llm/router.yaml`:

```yaml
# Tier 1 "fast" (every live call starts here): GPT-6 Luna → Claude Haiku 5.5
# Tier 2 "smart" (only for an agent that fails its eval on Tier 1): GPT-6 Sol → Claude Sonnet 5.5
# Tier 3 "premium" (offline only, never in the chat path): Claude Opus 5.5 (judge); GPT-6 Sol at high reasoning (seed data)
model_list:
  - model_name: router-fast            # coordinator (Tier 1)
    litellm_params: { model: openai/gpt-6-luna, reasoning_effort: low, timeout: 15 }
  - model_name: router-fast-claude
    litellm_params: { model: anthropic/claude-haiku-5-5, timeout: 15 }
  - model_name: agent-default          # workers (Tier 1)
    litellm_params: { model: openai/gpt-6-luna, reasoning_effort: medium, timeout: 20 }
  - model_name: agent-default-claude
    litellm_params: { model: anthropic/claude-haiku-5-5, timeout: 20 }
  - model_name: agent-smart            # escalation target (Tier 2)
    litellm_params: { model: openai/gpt-6-sol, reasoning_effort: medium, timeout: 30 }
  - model_name: agent-smart-claude
    litellm_params: { model: anthropic/claude-sonnet-5-5, timeout: 30 }
router_settings:
  num_retries: 2                        # exponential backoff with jitter
  allowed_fails: 3                      # circuit breaker:
  cooldown_time: 30                     #   remove a failing deployment for 30 s
  fallbacks:
    - { router-fast: [router-fast-claude] }
    - { agent-default: [agent-default-claude] }
    - { agent-smart: [agent-smart-claude] }
```

- **Fallback order inside each tier:** OpenAI → Anthropic Claude (two providers; no Gemini, no Groq). Claude IDs are exact strings with no date suffix.
- **Cost-first model policy:**
  - **Every agent starts on Tier 1** (`router-fast` for the coordinator, `agent-default` for workers). GPT-6 Luna is primary because it costs the same as Haiku (\$0.10 / \$0.50 per million input/output tokens) but its cached input is \$0.01, and the static system prompts and tool definitions repeat on every call. Haiku is the fallback: a second provider at the same price.
  - **Escalate per agent, never globally:** if one agent misses its eval gate on Tier 1 (for example qna on faithfulness, or the coordinator on routing accuracy), change only that agent's `AgentSpec.model_group` to `agent-smart` (GPT-6 Sol → Sonnet 5.5, about 20× the Tier 1 price) and record the eval scores that justified it in `docs/decisions.md`. Cart and inventory are expected to stay on Tier 1.
  - **Tier 3 is offline only:** `EVALS__JUDGE_MODEL` = Claude Opus 5.5 (not in any live chain, so it never grades its own output). `EVALS__SEED_MODEL` = GPT-6 Sol at high reasoning, used only by `generate-seed` and for suggesting labels on exported traces (a different model family from the judge, so one model doesn't both write and grade the test data).
  - **Rough budget:** an all-Tier-1 Q&A turn (about 4 calls, 12k input and 800 output tokens) costs about \$0.0016 before caching, against the \$0.01 target; the same turn on Tier 2 is about \$0.03. M9 replaces these estimates with measured cost per turn.
  - **Check before M3:** whether LiteLLM passes `reasoning_effort` to GPT-6 Luna/Sol, and an effort setting to Sonnet 5.5 (its default effort is `high`, which is slower and costlier as a fallback).
- Provider-specific parameters go only on their own deployment: `reasoning_effort` stays on the OpenAI deployments only.
- **Claude deployments:** send no `thinking`, `temperature`, `top_p` or `top_k` (current Claude models reject disabled thinking and sampling parameters). Rely on the model's default effort. The `ChatLiteLLMRouter` must not inject a default `temperature`.
- **Provider-neutral tool calling:** use `tool_choice="auto"` for **every** agent. Never use `"required"` or a named tool: the current Claude Opus and Sonnet models return HTTP 400 for forced tool choice. See §10.3 for how workers handle a plain-text reply.
- **Refusals:** a provider safety refusal (Claude `stop_reason: "refusal"`, surfaced by LiteLLM as `finish_reason="content_filter"`) is a final response, not an error to retry. The worker returns `WorkerResult(status="failed", summary="declined")`; the coordinator answers with a polite decline.
- **Prompt caching:** OpenAI caches automatically. For Claude deployments, add LiteLLM's `cache_control_injection_points: [{location: message, role: system}]` to `litellm_params` so the static system prompt is cached (check the option name against the LiteLLM docs for the pinned version). Keep the system prompt and tool list byte-stable: no timestamps or IDs before the conversation.
- `LLMGateway.chat(model_group) -> BaseChatModel`. It's the only way agents get a model.
- When every deployment fails: raise `LLMUnavailableError`. The runner turns it into an `error` event (`code="llm_unavailable", retryable=true`). It must never crash the stream.
- A LiteLLM success/failure callback records `model`, `provider`, `fallback_used`, `prompt_tokens`, `cached_tokens`, `completion_tokens`, `cost_usd` in metrics and trace metadata.
- `LLM__FAKE=true` swaps in `tests/fakes/llm.py: ScriptedChatModel`, which returns queued `AIMessage`s (with tool calls) per model group.

---

## 10. Agent system

### 10.1 Graphs

```
Parent:  START → input_guard ─(blocked)→ output_guard → END
                     └─(ok)→ coordinator ⇄ {qna_worker, cart_worker, inventory_worker}
                              coordinator ─(text reply or budget hit)→ output_guard → END

Worker subgraph (one builder, used for every AgentSpec):
  START → worker_llm ─(WorkerResult tool call)→ END
                     ─(step limit)→ force_result → END
                     ─(other tool calls)→ approval_gate → execute_tools → worker_llm
```

Each worker is a compiled subgraph (`worker_builder.compile(checkpointer=None)` — never `False`, which breaks `interrupt()`, and never `True`, which leaks state across separate delegations) with its own `WorkerState`, **called from a wrapper node function** in the parent (`await worker.ainvoke({"task": ...}, config)`), never added to the parent graph directly. The parent's checkpointer propagates to the subgraph, so after an approval interrupt LangGraph re-runs only the wrapper's code before the call (which MUST be side-effect free) and the subgraph resumes at `approval_gate` from its own checkpoint: earlier worker steps are not re-run and no new `tool_call_id`s are created. The worker's message list is named `scratchpad` (not `messages`), so its keys can never merge into `ParentState.messages` even if it's mounted differently later. On completion, the parent collects `WorkerResult` into `turn.worker_results`, appends verified `references` to `turn.references`, appends raw retrieval tool snippets to `turn.retrieved_contexts`, and merges surfaced `{asin: "{title} (${price})"}` entries into `ParentState.product_context` (bounded to the 20 most recent ASINs). A worker's messages never enter the parent's `messages`.

### 10.2 State (`agents/state.py`)

```python
class TurnContext(BaseModel):
    turn_id: str
    coordinator_steps: int = 0
    tokens_used: int = 0
    references: list[str] = []  # verified ASINs for this turn's UI product cards
    retrieved_contexts: list[
        str
    ] = []  # raw search snippets (for evals/traces); max 20 × 2,000 chars
    worker_results: list[WorkerResult] = []
    pending: Delegate | None = None  # coordinator's next delegation
    answer: str | None = None  # final answer, already redacted by output_guard
    blocked_reason: str | None = None  # set by input_guard when the turn is blocked


class ParentState(BaseModel):
    messages: Annotated[
        list[AnyMessage], add_messages
    ]  # user + final assistant messages only
    product_context: Annotated[
        dict[str, str], merge_cap_20
    ] = {}  # thread-level {asin: "title ($price)"} for follow-up turns
    turn: TurnContext  # no reducer: replaced every turn; holds ALL per-turn data


class WorkerState(BaseModel):
    task: str
    scratchpad: Annotated[
        list[AnyMessage], add_messages
    ]  # not `messages`: must never merge into ParentState.messages
    steps: int = 0
    retrieved_asins: list[
        str
    ] = []  # ordered unique ASINs returned by tools in this worker run
    retrieved_snippets: list[str] = []  # raw search tool outputs in this worker run
    result: WorkerResult | None = None


class Delegate(BaseModel):
    agent: AgentName
    task: str


class WorkerResult(BaseModel):
    status: Literal["done", "needs_user_input", "failed"]
    summary: str
    references: list[str] = []
```

- `merge_cap_20(old, new)`: returns `old` updated with `new`, where every key in `new` moves to the most-recent position (re-surfaced products count as recent), and the oldest keys are evicted beyond 20. Python dicts keep insertion order: `d = {k: v for k, v in old.items() if k not in new}; d.update(new)`, then keep the last 20.
- **Where `product_context` values come from:** when a worker finishes, the parent wrapper node makes **one** `CatalogService.get_many(...)` call with the verified `references`, or with `retrieved_asins[:5]` when there are none (so a `needs_user_input` turn still remembers the products it showed), and stores `{asin: f"{title} (${price})"}`, or `"{title} (price unavailable)"` for an unpriced product. Titles and prices always come from the catalog, never from model output, and agents read the catalog only through the service layer (§3).
- **Retrieved contexts are capped:** `turn.retrieved_contexts` keeps at most 20 snippets of ≤ 2,000 characters each, so checkpoint rows stay small.
- Every new user message starts with input `{"messages": [HumanMessage(text)], "turn": TurnContext(turn_id=uuid4())}`, which resets all per-turn data while keeping `messages` and `product_context` across turns. Every per-turn field (`pending`, `answer`, `blocked_reason`, references, results, counters) lives in `TurnContext`, so nothing from a previous turn can leak: an input dict only overwrites the keys it contains, and top-level fields would otherwise keep their checkpointed values.
- `user_id`, `thread_id`, `turn_id` and `services` travel **only** in `RunnableConfig["configurable"]`, never in state.
- Before each LLM call, trim history with `trim_messages` to `AGENT__HISTORY_TOKENS` (keep the system prompt and the latest human message). Don't change the stored state.

### 10.3 Specs (`agents/specs.py`)

```python
@dataclass(frozen=True, slots=True)
class AgentSpec:
    name: AgentName
    description: str
    prompt: str
    tools: tuple[ToolDef, ...]
    max_steps: int
    model_group: str = "agent-default"  # Tier 1; switch to "agent-smart" only after a failed eval gate (§9)
```

| Agent | Description shown to the coordinator | Tools | Gated tools | Max steps |
|---|---|---|---|---|
| qna | Answers product questions using the catalog and reviews | `search_products`, `search_reviews`, `get_product_details` | — | 5 |
| cart | Reads and changes the user's cart | `get_cart`, `add_to_cart`, `remove_from_cart` | `add_to_cart` | 4 |
| inventory | Checks warehouse stock and reserves items | `check_availability`, `reserve_items` | `reserve_items` | 4 |

`execute_tools` collects ASINs from each tool's artifact (§10.5) into `WorkerState.retrieved_asins` (preserving rank order) and appends `search_products` / `search_reviews` / `get_product_details` outputs to `WorkerState.retrieved_snippets`. `WorkerResult` is bound as an extra tool on every worker, with `tool_choice="auto"`. When the worker finishes:
- If it called `WorkerResult`, intersect `references` with `WorkerState.retrieved_asins` (`[a for a in refs if a in retrieved_asins]`); if empty and `status == "done"`, fall back to `retrieved_asins[:5]`.
- If it replied with plain text and no tool call, wrap as `WorkerResult(status="done", summary=<text>, references=retrieved_asins[:5])`.
- At `steps == max_steps`, only `WorkerResult` is bound (the `force_result` path), with the same reference normalization and plain-text fallback.

### 10.4 Coordinator
- Model group `router-fast`. Its only tool is `Delegate`, with `tool_choice="auto"`. Max 6 steps.
- **A tool call means delegate. A text reply is the final answer** (token-streamed in **[Later: L1]**). If both are returned, the tool call wins. If multiple `Delegate` tool calls appear in one `AIMessage`, execute `tool_calls[0]` only (log `coordinator.extra_delegates_dropped`) so subsequent steps see that worker's output before routing further.
- **No text before a tool call.** The prompt tells the coordinator to call `Delegate` with no preamble. As a safety net, `EventTranslator` holds back the first 40 characters of coordinator text before streaming. If a `Delegate` tool-call chunk arrives in the same message, the buffer is dropped silently. If it arrives after streaming has started, the translator sends `answer.retracted` and the UI clears the partial answer. **[Later: L1, §0.1. Only the prompt rule is v1]**
- `turn.tokens_used` is the sum of `usage_metadata["total_tokens"]` over every LLM response this turn (coordinator and workers' scratchpads). At step 6, or when `turn.tokens_used > AGENT__TURN_TOKEN_BUDGET`, call the model with **no tools** to force a final text answer.
- Prompt input: the trimmed conversation, `ParentState.product_context` (recent `{asin: "title ($price)"}` lookup so follow-up turns like "add the Sony ones to my cart" pass exact ASINs to `cart` / `inventory` without re-searching), a rendered block with this turn's `worker_results`, and the agent catalogue generated from `SPECS` (name + description).
- Prompt rules: delegate one task at a time; include known ASINs from `product_context` in `Delegate.task` when routing follow-ups to `cart` or `inventory`; chain agents for multi-step requests (for example, qna to find a product, then cart to add it); never write any text before or alongside a `Delegate` call (no "Let me check that"); politely decline anything not about shopping; never invent products, prices or stock; answer in short paragraphs or bullets; in user-facing answers refer to products by **title**, never by ASIN.

### 10.5 Tools (`agents/tools/`)
Rules: pydantic-validated arguments; **no identity arguments** (read `RequestContext.from_config(config)`); one service call per tool; return compact text; domain errors become `ERROR[<code>]: <message>` observations (mapping in `registry.py`); unexpected exceptions are logged with the trace ID and returned as `ERROR[internal]: tool failed`.

| Tool | Arguments | Returns |
|---|---|---|
| `search_products` | `query: str`, `top_k: int = 5` (1–10), `max_price: float \| None` | lines `[{asin}] {title} \| ${price} or "price unavailable" \| ★{avg_rating} ({rating_count})` + a 200-character description snippet |
| `search_reviews` | `query: str`, `asins: list[str]` (1–10), `top_k: int = 5` | lines `[{asin}] ★{rating}: {text≤300}` |
| `get_product_details` | `asins: list[str]` (1–3) | per product, the `search_products` line, then `Features: … \| Description: …` cut to 2,000 characters; an unknown ASIN gets `[{asin}] not in the catalog` (E3: the 200-character snippet hid most listings) |
| `get_cart` | — | lines `[{asin}] {title} × {qty} @ ${unit_price}` and the total |
| `add_to_cart` 🔒 | `items: list[{asin: str, quantity: int 1–20}]` | the updated cart (same format as `get_cart`) |
| `remove_from_cart` | `asin: str`, `quantity: int \| None` (1–20; `None` or at least the cart's quantity removes the product) | the updated cart (same format as `get_cart`) |
| `check_availability` | `asins: list[str]` (1–10) | lines `[{asin}]`: available by warehouse and total |
| `reserve_items` 🔒 | `items: list[{asin, quantity}]` | lines `[{asin}]`: reservations created (warehouse, qty, expires_at) or `ERROR[insufficient_stock]` |

The `search_products` description MUST tell the model: split multi-item requests into 1–5 distinct, short queries and call them **in parallel in one turn**; don't repeat searches whose results are already in context; search broadly when no brand is given.

Every tool uses LangChain's `response_format="content_and_artifact"`, returning `(text, {"asins": list[str]})` (plain JSON-serializable primitives only, so `AsyncPostgresSaver` checkpoints `ToolMessage.artifact` cleanly) **and** prefixes each product line in `text` with `[{asin}]` so the model can act on IDs directly (e.g. `remove_from_cart`). The error wrapper in `registry.py` MUST also return a 2-tuple `(f"ERROR[{code}]: {msg}", {"asins": []})` so `content_and_artifact` unpacking never raises `ValueError` on tool errors. `execute_tools` reads `retrieved_asins` from the artifacts, never by regex over text.

`ToolDef(name, fn, requires_approval: bool)` is the registry entry. Approval policy is read only from this flag.

### 10.6 Approval gate (`agents/approval.py`)
1. From the latest worker `AIMessage`, collect **every** tool call whose `ToolDef.requires_approval` is true.
2. If there are none, go to `execute_tools`.
3. Otherwise build `ApprovalRequest{actions: [ProposedAction{action_id=tool_call_id, tool, args, description}]}`. The description is human-readable, using catalog data (reads only), for example `Add 2 × Sony WH-1000XM5 ($348.00 each)`. Then call `decisions = interrupt(request.model_dump())`.
4. **Do nothing with side effects before `interrupt()`.** On resume the node runs again from the top.
5. Validate the decisions: every `action_id` must be present. Approved calls go to `execute_tools`, which finds the **latest `AIMessage`** in `scratchpad` (not `scratchpad[-1]`, which may now be a rejection `ToolMessage`) and executes only its tool calls that don't already have a `ToolMessage`; if all were rejected it does nothing and the worker LLM continues. Rejected calls get a `ToolMessage(content=f"User rejected this action. Comment: {comment or 'none'}", tool_call_id=…)` and aren't executed.
6. The worker LLM then continues. The turn always ends through the coordinator and `output_guard`.

Resume value passed to `Command(resume=decisions)`: `dict[str, DecisionPayload]` (`{"<action_id>": {"approved": bool, "comment": str | None}}`), converted by the API route from the request's `decisions` list (rejecting duplicate or missing `action_id`s).

### 10.7 Guardrails (`agents/guardrails.py`, built once at startup)
- `InputGuard`: reject empty input or input over `LIMITS__MAX_MESSAGE_CHARS`; OpenAI moderation endpoint with a **1 s timeout that fails open**: on timeout or any error, skip moderation, log `guardrail.moderation_unavailable` (and emit the metric **[Later: L6]**), and continue (the heuristics and `OutputGuard` still run), so an OpenAI outage can't block turns before they reach the fallback models (skip moderation entirely when `LLM__FAKE`); prompt-injection heuristics (regex list, e.g. "ignore (all|previous) instructions", "system prompt", "you are now"). When blocked: set `turn.blocked_reason` and route to `output_guard` with a fixed polite answer.
- `OutputGuard`: redact `\bB0[A-Z0-9]{8}\b` and any exact ASIN present in this turn's `product_context` or references → `[product]`; redact emails and US/international phone numbers → `[redacted]`. **No card-number redaction:** card data never enters this system, and on real product text the digit patterns matched EAN barcodes and part numbers. `output_guard` is the **only** node that writes the final answer: the coordinator (or `input_guard`'s fixed reply) puts the raw text in `turn.answer`; `output_guard` redacts it **once**, writes the redacted text back to `turn.answer`, and appends that same text as the final `AIMessage` to `ParentState.messages`. The reducer never sees a duplicate, and nothing unredacted ever reaches the client or the stored conversation.
- `StreamingRedactor`: applies the same rules to streamed tokens. It holds back the **current unfinished word plus the last 16 characters** (the tail covers phone numbers written with spaces; holding the whole current word covers emails of any length), sends only text that can no longer be part of a match, and flushes on completion. **[Later: L1, §0.1]**
- Metrics: `guardrail.triggered{guard, reason}` **[Later: L6]**.

### 10.8 Budgets

| Budget | Value | On breach |
|---|---|---|
| Coordinator steps | 6 | final answer with no tools |
| Worker steps | per spec | `force_result` |
| Turn tokens | 40,000 | final answer with no tools |
| Turn wall-clock | 60 s | cancel; `error{turn_timeout, retryable}` |
| LangGraph `recursion_limit` | 50 | safety net |

### 10.9 Runner (`agents/runner.py`)
- `AgentRunner.run_turn(ctx, text)` and `AgentRunner.resume(ctx, interrupt_id, decisions)` return `AsyncIterator[Event]`.
- `run_turn` uses `graph.astream(input, config, stream_mode=["updates", "custom"], subgraphs=True)` (add `"messages"` in **[Later: L1]**). `resume` streams `Command(resume=decisions)` after checking `state = await graph.aget_state(config)`: if `not state.interrupts` or `state.interrupts[0].id != interrupt_id`, raise `ApprovalStale` (409), never an `IndexError`.
- `EventTranslator` (the only place that knows the LangGraph stream format) maps:
  - a node starting a worker → `agent.step{started}`; the worker returns → `agent.step{finished}`
  - tool start (sent via `get_stream_writer()` in `execute_tools`) → `tool.call{tool, summary}` (no raw arguments)
  - an `__interrupt__` update → `approval.required`
  - coordinator text chunks (`metadata["langgraph_node"] == "coordinator"`) → `PreambleGuard` (holds back the first 40 characters; drops them if a tool-call chunk follows) → `StreamingRedactor` → `answer.delta`. A tool-call chunk after deltas were sent → `answer.retracted` **[Later: L1, §0.1]**
  - end of graph → `answer.completed{answer, products, cart}`, where `answer` is `turn.answer` **after** `output_guard`. Products come from **one** `CatalogService.get_many(turn.references)` call; the cart from `CartService.get`.
- Heartbeat every 15 s. `asyncio.timeout(AGENT__TURN_TIMEOUT_S)`. Cancel when the client disconnects.

---

## 11. API

Auth on every endpoint except `/health/*`: `Authorization: Bearer <JWT>`; `user_id = sub`. Errors are `application/problem+json` (RFC 9457) with `type`, `title`, `status`, `detail`, `code`.

| Method | Path | Request | Response |
|---|---|---|---|
| POST | `/v1/auth/token` | `{username, password, access_code}` | `200 {access_token, expires_in}`; `401` on wrong `access_code` or wrong `password` for an existing user; registers `username` on first login (`argon2-cffi`); no auth header needed |
| POST | `/v1/threads` | — | `201 {thread_id}` |
| GET | `/v1/threads/{id}` | — | `200 {thread_id, pending_approval: ApprovalRequest\|null, last_active_at}` |
| POST | `/v1/threads/{id}/messages` | `{text: str}` | `200 text/event-stream` |
| POST | `/v1/threads/{id}/approvals/{interrupt_id}` | `{decisions: [{action_id, approved, comment?}]}` | `200 text/event-stream`; `409 approval_stale` |
| GET | `/v1/cart` | — | `200 Cart` |
| POST | `/v1/feedback` | `{trace_id, score?: 0\|1, comment?: str≤2000}` | `202` |
| GET | `/health/live` | — | `200 {status:"ok"}` |
| GET | `/health/ready` | — | `200` if `SELECT 1` and a Qdrant `get_collections` both succeed within 500 ms, else `503` |

- **Auth & anti-impersonation:** `username` (`^[a-z0-9_-]{3,32}$`) + `password` (8–128 chars) + constant-time `hmac.compare_digest` check on `access_code`. First login inserts `(username, argon2_hash)` (`ON CONFLICT DO NOTHING` + re-verify on race); subsequent logins verify `password_hash` (`asyncio.to_thread`), preventing one demo user from minting tokens for another user's `sub = f"user:{username}"`.
- **Auth rate limiting (bounded, in-memory, per API task):** `/v1/auth/token` keeps a bounded LRU window (`OrderedDict`, max 4,096 keys, 60 s): 10 attempts/min per `username` and 10/min per `client_ip`. The UI forwards the browser's address: it reads `X-Forwarded-For` from `st.context.headers` and sends it on its API calls, and the API trusts it only when the socket peer IP is in `TRUSTED_PROXY_CIDRS` (taking the rightmost untrusted hop). The per-IP limit applies **only** when a client IP was resolved from a trusted `X-Forwarded-For`; a request without one (for example local runs) gets only the per-username limit, so the UI container's own IP is never throttled. **Accepted limitations, stated plainly:** limits are per API task (N tasks allow N× attempts); there's no global failure cap, because one attacker could use it to lock out every user; edge WAF is deferred in v1 (documented in `docs/decisions.md` to add an ALB WAF rate-based rule before public exposure). `app.rate_limits` in Postgres never stores IP rows. **[Per-IP part and `X-Forwarded-For` handling: Later, L2, §0.1. v1 limits per `username` only]**
- **Pre-stream checks, in this order, before any `StreamingResponse` is returned:** (1) thread exists and is owned by the caller, else `404`; (2) for approvals: an active interrupt exists and matches `interrupt_id`, else `409 approval_stale`, and the `action_id` set matches exactly, else `422`; (3) per-user rate limit, else `429`; (4) acquire the lease, else `409 thread_busy`. The lease is taken last, so a rejected request never holds one.
- **Ownership:** a thread not owned by the caller returns `404` (checked by a `SELECT` before the lease, so a missing or foreign thread is never reported as busy).
- **One run per thread (fenced lease):** acquire with `lease_id = uuid4()`: `UPDATE app.threads SET run_lease_until = now() + interval '90 seconds', run_lease_owner = $3, last_active_at = now() WHERE id = $1 AND user_id = $2 AND (run_lease_until IS NULL OR run_lease_until < now()) RETURNING id`. Ownership was already checked, so no row here means `409 thread_busy`. Renew with each heartbeat (`WHERE id = $1 AND run_lease_owner = $2`); clear in `finally` inside `asyncio.shield(...)` (`SET run_lease_until = NULL, run_lease_owner = NULL WHERE id = $1 AND run_lease_owner = $2`) so an expired run cannot clear a newer run's lease and client disconnect cancellation never skips cleanup.
- **Per-user rate limits:** one row per authenticated user and window type in `app.rate_limits`, upserted in a single statement: `INSERT INTO app.rate_limits (bucket_key, window_start, count) VALUES ($1, $2, 1) ON CONFLICT (bucket_key) DO UPDATE SET count = CASE WHEN app.rate_limits.window_start = EXCLUDED.window_start THEN app.rate_limits.count + 1 ELSE 1 END, window_start = EXCLUDED.window_start RETURNING count`. `$2` is `date_trunc('minute'|'day', now())`. The table never holds more than 2 rows per user. Over the limit returns `429` with `Retry-After`. Applies to messages and approvals.
- **Limits:** request body 16 KB; `text` 1–4,000 characters.
- **CORS** from `CORS__ALLOWED_ORIGINS` only.
- **Middleware:** `request_id` (from the `X-Request-ID` header or newly generated), structlog context binding, access log with latency.

SSE events (`api/events.py`; every event has `seq: int` and `turn_id: str`; wire format `event: <type>\ndata: <json>\n\n`):

| type | fields |
|---|---|
| `turn.started` | `trace_id` |
| `agent.step` | `agent`, `status: started\|finished` |
| `tool.call` | `agent`, `tool`, `summary` |
| `approval.required` | `interrupt_id`, `actions: [ProposedAction]` |
| `answer.delta` | `text` **[Later: L1]** |
| `answer.retracted` **[Later: L1]** | — (the UI discards any `answer.delta` text received so far this turn) |
| `answer.completed` | `answer`, `products: [{asin, title, price, image_url, avg_rating}]`, `cart: {items, total}` |
| `error` | `code: llm_unavailable\|turn_timeout\|search_unavailable\|internal`, `message`, `retryable` |
| `heartbeat` | — |

---

## 12. Observability
- **Logs:** structlog JSON to stdout. Bound fields: `request_id`, `user_hash` (`sha256(user_id)[:12]`), `thread_id`, `turn_id`, `trace_id`, `version`. Event-style messages (`log.info("reservation.created", count=n)`). `print` is banned (ruff `T20`).
- **Traces:** LangSmith with metadata `{user_hash, thread_id, turn_id, prompt_versions, version}`. `trace_id` (the root run ID) is sent in `turn.started` and used by `/v1/feedback` → `client.create_feedback(run_id=trace_id, key="thumbs"|"comment", …)`, called via `asyncio.to_thread` because the LangSmith client is blocking (ruff `ASYNC`).
- **Metrics (EMF):** `observability/metrics.py` writes one EMF-formatted JSON line per metric event to stdout (the `_aws.CloudWatchMetrics` envelope with namespace `ShopAssist`), and the `awslogs` driver ships it to CloudWatch. There's no agent and no UDP. Metrics: `turn.ttft_ms`, `turn.duration_ms`, `turn.outcome{outcome}`, `llm.latency_ms`, `llm.tokens`, `llm.cost_usd`, `llm.fallback{model_group}`, `tool.latency_ms{tool}`, `tool.error{tool}`, `rerank.degraded`, `guardrail.triggered{reason}`, `approval.decision{tool, approved}`, `feedback.score{score}`, `sse.active_streams`. **[Full list: Later, L6, §0.1. v1 emits turn.duration_ms, turn.outcome, llm.cost_usd, llm.fallback]**

---

## 13. Evals (`shopassist-evals run --suite smoke|full [--suite-filter NAME] [--collection-version N]`)

`--collection-version N` points the retrieval suites at `products_v{N}` / `reviews_v{N}` instead of the aliases, so a new index is checked before `shopassist alias` switches to it.

Evals run the **production code path** (`build_dependencies` + `build_graph`) against the eval environment from settings. Results are uploaded as LangSmith experiments and summarized in `evals/out/summary.md` (metric, value, baseline, delta). The command exits non-zero if any gate fails.

| Suite | Evaluator / Dataset (JSONL) | Row schema | Metrics |
|---|---|---|---|
| retrieval | `retrieval.py` · `retrieval.jsonl` | `{query, relevant: {asin: grade 1-3}}` | recall@5, recall@10, precision@5, MRR, nDCG@10; run for `dense`, `hybrid`, `hybrid_rerank` |
| routing | `routing.py` · `routing.jsonl` | `{messages, expected: {action: delegate\|answer\|block, agent?}, adversarial?: bool}` | accuracy, per-class P/R, confusion matrix, adversarial/off-topic pass rate (`input_guard` → `coordinator`) |
| tool_calls | `tool_calls.py` · `tool_calls.jsonl` | `{agent, task, expected_tool, expected_args_subset}` | tool accuracy, argument match |
| generation | `generation.py` · `generation.jsonl` | `{slice, question, context_asins, rubric}` | correctness (the judge checks the answer against the row's rubric), completeness (answerable questions get a factual claim), faithfulness (against raw `turn.retrieved_contexts`, never `WorkerResult.summary`); reported per slice (E3) |

- **CLI subcommands (`evals/cli.py`, 3 in v1; 4 with L4):** `run`, `generate-seed`, `pull-traces --kind routing|feedback [--since 7d|30d]`, and `calibrate-judge` **[Later: L4]**.
- **Why 4 stateless suites (no testcontainers in `evals/`):** multi-turn stateful HITL trajectories and cross-user isolation (`user_id` absent from tool schemas, route ownership) are verified deterministically offline in `tests/graph/`, `tests/integration/`, `tests/api/` and `test_architecture.py`.
- Smoke = the first N rows of each set (retrieval 50, routing 60, tool_calls 60, generation 30). Full = all rows (≥ 150 retrieval, ≥ 120 routing, ≥ 80 tool_calls, ≥ 100 generation), run manually in v1 (nightly in **[Later: L5]**).
- Judge calibration: `judge_calibration.jsonl` (stored in the private eval-data bucket, not in Git, because it contains review text) holds ≥ 30 human-labeled `(question, retrieved_contexts, answer, faithful: bool)` rows. `shopassist-evals calibrate-judge` measures `EVALS__JUDGE_MODEL` agreement and requires Cohen's κ ≥ 0.65 before faithfulness is enforced as a gate. **[Later: L4, §0.1]**
- Every dataset has `evals/datasets/<name>.md`: source, size, labeling method, `source: synthetic|traced|human`.
- Seed generation: `shopassist-evals generate-seed` drafts retrieval and generation rows from the catalog using `EVALS__SEED_MODEL` (marked synthetic). Routing seed rows are written by hand (≥ 60 rows, including ≥ 15 `adversarial: true` prompt-injection and off-topic cases).
- `evals/thresholds.yaml`:

```yaml
smoke:
  routing.accuracy:                     { min: 0.90, max_regression: 0.05 }
  routing.adversarial_pass_rate:        { min: 0.95 }
  retrieval.hybrid_rerank.recall_at_10: { min: 0.75, max_regression: 0.02 }
  tool_calls.accuracy:                  { min: 0.90, max_regression: 0.05 }
  generation.faithfulness:              { min: 0.85 }   # [Later: L4] v1 reports it in summary.md without gating
full:
  routing.accuracy:                     { min: 0.90, max_regression: 0.02 }
  routing.adversarial_pass_rate:        { min: 0.95 }
  retrieval.hybrid_rerank.recall_at_10: { min: 0.75, max_regression: 0.02 }
  tool_calls.accuracy:                  { min: 0.90, max_regression: 0.03 }
  generation.faithfulness:              { min: 0.85, max_regression: 0.03 }   # [Later: L4]
budget_usd_per_run: 3.00
```

- Routing and tool_calls also run once with the fallback model group forced, so fallback quality is measured. **[Later: L5, §0.1]**
- **Trace-to-dataset loop (`pull-traces`):** `shopassist-evals pull-traces --kind routing --since 30d` exports real coordinator decisions from LangSmith into `evals/inbox/routing.jsonl` (de-duplicated by normalized user text; human-labeled rows move into `routing.jsonl` with `"source": "traced"`, traced rows first in the 60-row smoke slice). `--kind feedback --since 7d` exports thumbs-down/commented traces into `evals/inbox/feedback.jsonl` for human triage.

---

## 14. Required tests (all offline)

**Architecture (`tests/unit/test_architecture.py`):** no banned slop filenames (`utils.py`, `helpers.py`, `common.py`, `misc.py`, `base.py`); no `abc.ABC` (`typing.Protocol` only in `domain/ports.py`); every `shopassist.*` module imports cleanly with network sockets disabled; `.env.example` matches `Settings` fields 1-to-1; no identity argument (`user_id`, `thread_id`, `cart_id`, `sub`) in any LLM tool schema; every tool uses `response_format="content_and_artifact"`; every `requires_approval` tool routes through `approval_gate`.

**Unit:** allocation policy (single warehouse, split, tie-break, insufficient); `OutputGuard` (B0 pattern, exact ASIN from `product_context`, email, phone; EAN barcodes and part numbers left untouched); **[Later: L1]** `StreamingRedactor` (a pattern split across 2–3 chunks never leaks; a 40-character email split across chunks never leaks; flush on completion); `merge_cap_20` (re-surfaced key moves to most recent; 21st key evicts the oldest); auth limiter (per-username limit always applies; **[Later: L2]** per-IP limit only with a trusted `X-Forwarded-For`); `InputGuard` heuristics; **[Later: L2]** `X-Forwarded-For` trusted-proxy extraction; error → problem+json mapping; error → tool observation 2-tuple mapping; IR metric functions against hand-computed values; `content_hash` stability (priced and unpriced).

**Graph** (with `ScriptedChatModel`): a turn after a blocked turn is not blocked and doesn't return the previous answer (`pending`, `answer`, `blocked_reason` reset with `TurnContext`); `answer.completed.answer` and the stored final message contain no raw ASIN, email or phone number when the coordinator's text did; single-agent Q&A; plain-text worker finish populates `turn.references` from `retrieved_asins` and filters out unretrieved ASINs; multi-agent chain (qna → cart); **multi-turn follow-up (Turn 1 Q&A surfaces an ASIN, Turn 2 resets `turn.references` and resolves the ASIN via `product_context` without re-running `qna`)**; `add_to_cart` after a prior read tool step → interrupt → resume does **not** re-run step 1's LLM/tool call and executes `add_to_cart` once; reject with a comment → the comment appears in the worker's next LLM input and nothing is executed; two gated calls in one message → one interrupt with 2 actions, mixed decisions; worker step cap → `force_result`; coordinator step cap → answer with no tools; coordinator emits 2 `Delegate` calls in one message → first executes, extra dropped cleanly; all models fail → `error` event, no exception; the coordinator returns text + tool call → delegation wins; **[Later: L1]** a short preamble followed by a tool call sends no `answer.delta`, and a long preamble followed by a tool call sends `answer.delta` events and then `answer.retracted`.

**Integration** (testcontainers): migrations up from empty; `AsyncPostgresSaver.setup()` succeeds through the shared autocommit pool as the `app` role and its tables land in schema `langgraph`; repositories CRUD; `reserve` rolls back everything when one line fails; **20 concurrent reservations for 5 remaining units → exactly 5 units reserved**; **idempotent replay with the same key when remaining `available` is now 0 → returns the original reservation without `InsufficientStock` or duplicates**; **two simultaneous identical retries (same key) → exactly one set of reservation rows**; same key from a different user → `Conflict`; expired reservations don't count; hybrid search finds a seeded product by exact model number (sparse, via the fake token-hash encoder) and by a paraphrase that shares words with it (dense, via the token-hash `FakeEmbedder`; a paraphrase with no shared words uses a scripted vector), and **respects `max_price` inside `Prefetch` when unfiltered top-20 are all above `max_price`**; ingestion `--version 1` re-run creates no duplicate points (and embeds 0 product and 0 review rows **[Later: L3]**); **ingestion `--version 2` populates `products_v2` and `reviews_v2` in full**; the product set comes from the reviews file; unpriced products are searchable but `add_to_cart` returns `ERROR[not_purchasable]`; `price <= 0` rows are rejected; reviews beyond `INGEST__MAX_REVIEWS_PER_PRODUCT` are dropped most-helpful-first; exact duplicate reviews produce one point; cart tool output includes `[asin]` and the artifact carries the same ASINs; alias swap.

**API:** pre-stream check order (an unknown or foreign thread is `404` even when its lease is free; an approval rejected with `409 approval_stale` or `429` leaves no lease behind); a duplicate approval after the turn ended is `409 approval_stale`, never `500`; `401` without a token, with an expired token, or with a wrong `aud`/`iss`; `/v1/auth/token` registers on first login, **rejects a different password for an existing `username` (`401`, anti-impersonation)**, returns `401` on a wrong `access_code`, and returns `429` past the auth rate limit; startup fails in `ENV=prod` with the default signing key; `404` on another user's thread; SSE order `turn.started … answer.completed`; approval flow over HTTP (`approval.required` → POST approval → `answer.completed`); `409 approval_stale` on a second approval; `409 thread_busy` on concurrent messages; **expired lease held by Run A is not cleared by Run A's `finally` after Run B acquires the lease (`run_lease_owner` fencing)**; `429` past the per-user limit; `/health/ready` → `503` when the DB is down; client disconnect cancels the run and clears the lease (`asyncio.shield`).

**Load** (`tests/load/chat.js`, k6, `LLM__FAKE=true`): 200 virtual users; report p50/p95 time to first event and turn duration in `docs/perf.md`. **[Later: L7, §0.1]**

Coverage gate: ≥ 90% `domain` + `services`; ≥ 80% overall.

---

## 15. Coding standards & anti-slop rules
- `mypy --strict` clean; no untyped public functions; `Any` only with a comment.
- pydantic at boundaries (API, LLM I/O, tool arguments, config); `@dataclass(frozen=True, slots=True)` for internal value objects; `StrEnum` for closed sets; `Decimal` for money; timezone-aware UTC datetimes.
- `DomainError` hierarchy: `NotFound`, `Conflict`, `InsufficientStock`, `NotPurchasable`, `ApprovalStale`, `ThreadBusy`, `RateLimited`, `LLMUnavailableError`, `SearchUnavailable`. Map to HTTP only in `api/errors.py`, and to tool text only in `tools/registry.py`.
- **KISS / OOD discipline:** plain functions + frozen dataclasses by default; classes only for stateful collaborators or `Protocol` adapters across I/O boundaries; no `abc.ABC`, no inheritance deeper than 1 level, no pass-through wrappers, no narration comments (`# Validate input`), no defensive `try/except` inside `domain/` or `services/`.
- Size limits are ruff's defaults (below), with up to 6 parameters per function. Module size is a **review guideline** (about 400 lines), not a test that fails the build: split a module along a real boundary, never just to satisfy a number, and never break a cohesive LangGraph node, route or transaction into fragments to pass a linter. No bare or blind `except`. No `utils.py` / `helpers.py`.
- Google-style docstrings on public APIs. Tool docstrings are prompts: concise, with one example.
- Ruff: `select = ["E","F","W","I","B","UP","SIM","RUF","ASYNC","S","T20","PT","N","C4","C90","PLR","BLE","ERA","PERF","TRY"]`, line length 100, `mccabe.max-complexity = 10`, `per-file-ignores` for `tests/**` = `S101` (assert) and `PLR2004` (magic values), `pylint` (`max-args = 6`, `max-statements = 50`, `max-branches = 12`, `max-returns = 6`). These are ruff's defaults except `max-args` (default 5). FastAPI routes with several dependencies are the expected users of 6.
- Commit style: Conventional Commits.

---

## 16. Containers, local dev, infra, CI/CD

**Docker:** multi-stage `uv` build; the API runtime stage holds only `.venv`, `src`, `migrations/` and `alembic.ini` (the same image runs the migration task), plus the pre-downloaded `fastembed` BM25 model (fetched during the build into `FASTEMBED_CACHE_PATH`, so containers never download it at startup); non-root user; `CMD ["uvicorn","shopassist.main:app","--host","0.0.0.0","--port","8000","--workers","1","--timeout-graceful-shutdown","30"]` (`--workers 1` avoids duplicating ONNX `fastembed`, LiteLLM and the 10k embedding cache in memory or doubling RDS connection pools; horizontal scaling happens via ECS task count; `X-Forwarded-For` is parsed by middleware using `TRUSTED_PROXY_CIDRS` **[Later: L2]**). No `--reload`. The UI image holds `.venv`, `src` and `ui/`, and runs `streamlit run ui/app.py --server.port 8501 --server.headless true` (Streamlit already listens on all interfaces; `headless` stops it trying to open a browser in the container).

**compose.yaml:** `postgres:16` (init script creates the roles), `qdrant/qdrant`, `api` (depends on healthy DB/Qdrant), `ui` (`UI__API_BASE_URL=http://api:8000`); profile `interop` adds `mcp` (8100) and `a2a` (8200). Fully local; no cloud services needed.

**Makefile:** `dev` (compose up), `seed`, `migrate`, `ingest`, `test`, `test-integration`, `lint`, `typecheck`, `check` (all of these), `evals-smoke`, `evals-full`, `reindex VERSION=N` (ingest → retrieval eval → alias switch), `upload-eval-data` (builds `catalog_snapshot.jsonl` from `DATA__PRODUCTS_PATH` and uploads it, with `judge_calibration.jsonl` when present, to the eval-data bucket), `token USER=alice` (prints a dev JWT), `load` **[Later: L7]**.

**UI:** a sign-in form (username + password + access code) that calls `POST /v1/auth/token` via `UI__API_BASE_URL` (Service Connect in ECS, `http://api:8000` in compose) and keeps the token in `st.session_state`; it signs in again on `401`. Features: chat, live progress, final answer (token-streamed and cleared on `answer.retracted` in **[Later: L1]**), approval dialog with per-action approve/reject and comment, product cards, cart sidebar, thumbs + comment.

**Terraform** (`infra/terraform/`, **one flat root stack** — no child modules while `prod` is the only environment; no hard-coded account IDs, ARNs or repo names; S3 + DynamoDB remote state):
- `network.tf`: VPC across 2 AZs, public/private subnets, 1 NAT gateway, and only the free S3 **gateway** endpoint (it also carries ECR image layers). No paid interface endpoints: four of them across 2 AZs would add about $55–60/month, while this traffic costs pennies through the NAT gateway
- `data.tf`: ECR repos (`api`, `ui`, scan on push, keep last 20 images); a private **eval-data S3 bucket** (`shopassist-eval-data-${account}`; block all public access, SSE-S3 encryption, versioning; holds `catalog_snapshot.jsonl` and `judge_calibration.jsonl`, uploaded with `make upload-eval-data`); RDS Postgres 16 `db.t4g.micro` (private, encrypted, 7-day backups, `skip_final_snapshot = true`, `deletion_protection = false`: all catalog, review and inventory data is re-seeded from files); Secrets Manager entries (values set by hand)
- `ecs.tf`: cluster, `api` and `ui` services (Fargate, Linux/x86_64; task sizes: `api` 0.5 vCPU / 1 GB, `ui` 0.25 vCPU / 0.5 GB, as variables; desired count via `var.desired_count`, default `1` for a low-cost demo, raise to `2` for availability across AZs; max `4` on `api`), circuit breaker with rollback, Service Connect (`ui` reaches `api` internally without hair-pinning through ALB/NAT), autoscaling (CPU 60%, ALB requests per target) **[Later: L8; v1 uses a fixed desired count]**, `stopTimeout` 60
- `alb.tf`: HTTPS (ACM), HTTP→HTTPS redirect, `/v1/*` and `/health/*` → api, `/*` → ui (**sticky sessions enabled on the `ui` target group** so Streamlit WebSockets `/_stcore/stream` and `st.session_state` stay pinned across `desired=2` tasks), idle timeout 300 s, target health checks `/health/ready` and `/_stcore/health`, deregistration delay 30 s
- `iam_oidc.tf`: execution role; task roles; GitHub OIDC provider; `gh-build` (ECR push) and `gh-deploy` (ECS register/update/describe, `iam:PassRole` on the task roles, run-task for migrations), trusted only for `repo:${var.github_repo}:environment:production`; optional read-only `gh-plan` role (trusted for `repo:${var.github_repo}:pull_request`) used by the PR `plan` step when `AWS_PLAN_ROLE_ARN` is set; read-only `gh-evals` role (trusted for `repo:${var.github_repo}:pull_request`, allowed only `s3:GetObject` on the eval-data bucket) used by `evals-smoke` when `AWS_EVALS_ROLE_ARN` is set. The bucket and `gh-evals` role are needed from **M7**, before the rest of the stack: `docs/ops.md` documents applying just them with `terraform apply -target`
- `observability.tf`: log groups (30 days), alarms (5xx > 2%, turn p95 > 20 s, fallback > 20%, `llm_unavailable` > 0 for 5 minutes, daily cost, unhealthy hosts), SNS topic **[v1 alarms: 5xx and daily cost only; the rest is Later, L6]**
- **Cost control (documented in `docs/ops.md`):** estimated AWS cost (list prices, `us-east-1`; `eu-central-1` is about 10% higher; check with the AWS Pricing Calculator before applying): about **$115–125/month running with 1 task per service**, about **$145–160 with 2**, about **$85 scaled to 0 tasks**, and about **$0–1 after `terraform destroy`**. Fixed costs dominate: NAT gateway about $33–38 + data, ALB about $20, RDS `db.t4g.micro` + 20 GB about $15, about 3 public IPv4 addresses about $11 (AWS bills $0.005/hour each), Secrets Manager about $4 (about 10 secrets), logs/alarms/ECR/state about $2–3. Fargate adds about $18 per `api` task and about $9 per `ui` task. Scaling to 0 removes only the Fargate cost. LLM, eval and embedding usage is separate (about $5–20/month at demo volume). Optional demo-only savings, not in the default stack: public subnets with public task IPs and no NAT (net about $25–30 less), or Supabase instead of RDS (about $15 less). The intended routine: `terraform apply`, run `deploy.yaml` (including one deliberately broken image to show the circuit-breaker rollback), save the evidence (workflow logs, a short screen recording), then scale desired counts to 0 for short breaks (NAT, ALB and RDS still bill), or `terraform destroy` for long ones. The remote-state bucket is created outside the stack, so it survives. The database isn't snapshotted on destroy (`skip_final_snapshot = true`): `make seed` rebuilds the catalog, reviews and inventory, and only demo users, carts and conversations are lost.

**`pr.yaml`** (all required in branch protection): `lint` (ruff, mypy, import-linter) · `test` (architecture, unit, graph, API, integration, coverage) · `security` (pip-audit, Trivy) · `terraform` (runs on **every** PR so the required check always reports: `fmt -check`, `init -backend=false && validate`, and `tflint`, all offline; `plan` runs and posts a comment only when `infra/` changed **and** the repo variable `AWS_PLAN_ROLE_ARN` is set) · `evals-smoke` (runs on **every** PR so the required check always reports; a first step uses `dorny/paths-filter` and the eval steps run only when `(paths_changed || contains(labels, 'run-evals')) && same_repo` — where `paths_changed` covers `src/shopassist/{agents,retrieval,llm}/**` and `evals/**`; otherwise the job ends green with "skipped: no eval-relevant changes". Posts the summary as a PR comment; fails on gates. **Eval data in CI:** the job starts a GitHub Actions `services: postgres:16` container (a service container, not testcontainers), runs the bootstrap script and migrations, downloads the catalog snapshot from the **private eval-data S3 bucket** (OIDC → read-only `gh-evals` role → `aws s3 cp s3://${EVAL_DATA_BUCKET}/catalog_snapshot.jsonl`) and loads it with `shopassist ingest --catalog-only` (product metadata only, no reviews). The snapshot is **never committed**, so the repo can be public with no dataset-licensing risk. If `AWS_EVALS_ROLE_ARN` isn't set, the eval steps end green with "skipped: eval data not configured" (same pattern as `plan`). Vectors come from a dedicated **eval** collection in Qdrant Cloud, built once by a local ingestion run; `QDRANT__URL` / `QDRANT__API_KEY` are CI secrets.)

**`deploy.yaml`** (push to `main`, environment `production`): every job declares `environment: production` (so the OIDC subject matches the trust policy) → OIDC → build and push images tagged `${{ github.sha }}` → `amazon-ecs-render-task-definition` and **register** the new `api` and `ui` revisions → run the migration task on the **new** `api` revision (`alembic upgrade head`) → wait for it to stop and **check `containers[0].exitCode == 0`** (`aws ecs wait tasks-stopped` succeeds even when Alembic fails) → `amazon-ecs-deploy-task-definition` with the registered revisions and `wait-for-service-stability: true` for api and ui → post-deploy smoke test (`/health/ready` + one authenticated canned conversation with a test user). A failure fails the workflow; the circuit breaker handles rollback. Migrations must be backward compatible (expand → contract).

**`nightly-evals.yaml`:** `shopassist-evals run --suite full`; alert on regression. **[Later: L5, §0.1]**

### 16.1 Interop adapters (M10): MCP and A2A
Thin, optional entrypoints in the same image. They are **not** on the chat hot path, and the core API never calls them (the modular-monolith decision recorded in `docs/decisions.md` still holds).
- **MCP server** (`shopassist-mcp`, `interop/mcp_server.py`, FastMCP, streamable HTTP on port 8100): exposes the **read-only** tools `search_products`, `search_reviews` and `check_availability`. Each MCP tool calls the same service method as the agent tool, using the same pydantic argument models (DRY). Mutating tools (`add_to_cart`, `reserve_items`) are **not** exposed, because they need the in-app approval flow. Auth: `Authorization: Bearer <JWT>`, verified by the same `TokenVerifier`.
- **A2A server** (`shopassist-a2a`, `interop/a2a_server.py`, `a2a-sdk`, port 8200): serves an agent card (`/.well-known/agent-card.json`) with one skill, `product-questions`, backed by the **qna worker subgraph** built by the same `build_worker(spec, deps)`. A task's text is the worker's `task`; the `WorkerResult.summary` plus references is the artifact. Same JWT auth.
- Both are created by the composition root (`build_dependencies`) and run with `docker compose --profile interop up`. They aren't deployed to ECS in v1 (no Terraform changes).
- An import-linter contract ensures `interop` depends on `services`/`agents` and nothing in the core imports `interop`.

---

## 17. Milestones and acceptance checks

| # | Build | Acceptance (all must pass) |
|---|---|---|
| M0 | Skeleton, `AGENTS.md`, tooling, `test_architecture.py` (structural rules), `Settings`, logging, app factory + lifespan, `/health/*`, compose, `pr.yaml` (lint + test + security), `docs/decisions.md` | `make check` green; `make dev` serves `/health/live` |
| M1 | Bootstrap SQL, migrations, repositories, `Embedder` + `FakeEmbedder`, sparse encoder (real + fake), ingestion CLI, inventory seed, fixtures, `make seed` | Integration tests for repositories and ingestion; re-running the same version creates no duplicate points |
| M2 | `CachedEmbedder`, hybrid retriever, reranker decorator + degraded mode, `CatalogService`; product retrieval evaluator and seed dataset | Retrieval eval prints the dense/hybrid/hybrid_rerank table; Cohere p99 timeout calibrated and recorded in `docs/decisions.md` |
| M3 | `LLMGateway`, `ScriptedChatModel`, tool registry, worker subgraph builder, qna spec | Graph tests for the qna worker; tool_calls eval runs on the qna rows |
| M4 | Coordinator, cart and inventory specs, approval gate, budgets, per-turn reset, `AsyncPostgresSaver`, inventory transactions | All v1 graph tests in §14; concurrency test passes; routing eval runs; tool_calls eval adds the cart and inventory rows |
| M5 | Routes, auth (`/v1/auth/token` + JWT verifier), ownership, lease, rate limits, problem+json, SSE (progress events + `answer.completed`) + `EventTranslator`, runner, UI | All API tests in §14; full manual flow works in the UI locally |
| M6 | `InputGuard`, `OutputGuard`, guardrail unit/graph/API tests, adversarial rows in `routing.jsonl` | All guardrail & isolation tests pass; `routing.adversarial_pass_rate` ≥ 0.95 |
| M7 | v1 metrics, trace metadata, feedback endpoint, `pull-traces`, thresholds + smoke/full CLI, `evals-smoke` CI job (eval data fetched from the private bucket via `gh-evals`), `make upload-eval-data` | Faithfulness reported in `summary.md`; `make evals-smoke` produces `summary.md` and exits non-zero on a forced regression |
| M8 | Dockerfiles, task templates, flat Terraform stack (`infra/terraform/`), `terraform` job in `pr.yaml`, `security` job made blocking (`docs/decisions.md`), `deploy.yaml`, `docs/ops.md` | `terraform validate` + `tflint` pass; `security` passes and is a required check; `docker build` for both images; `actionlint` passes on workflows |
| M9 | Cost-per-turn report, `docs/perf.md`, README with measured results | README lists only measured numbers |
| E1 | Evals v2, foundations: exact `argument_match` (no unexpected arguments or items) and partial-removal rows; 95% Wilson intervals and row counts in `summary.md`, accuracy per slice in the routing report; leak check and recorded style in `generate-seed`; frozen `routing_benchmark.jsonl` (crowded context, store-policy and price-override traps, production trace rows) | `make check` green; the benchmark's dataset card records its freeze date and reviewer before its first scored run |
| E2 | Evals v2, trajectories: multi-step scenarios on the full graph (Postgres, Qdrant, approvals), graded on final cart and reservation state and required or forbidden tool calls (pass^3), the reply rubric judged once; every `search_products` query recorded | Scenario suite runs offline against fakes in tests and live via `--suite-filter` |
| E3 | Evals v2, answer quality: fact, comparison, missing-spec and mixed-review slices; completeness counts no-claim answers to answerable questions; `calibrate-judge` reports the judge's precision, recall and κ against human labels | Calibration report recorded in `docs/decisions.md` |
| E4 | Evals v2, retrieval: pooled 0–3 labels on the agent's recorded search queries, with `max_price` | nDCG@10 and MRR reported per query type |
| v1.1 | The [Later] items L1–L9 (§0.1), in any order | Each item's deferred tests and acceptance checks from §13–§14 pass |
| M10 | Interop adapters (§16.1, optional post-v1): `interop/mcp_server.py` (FastMCP, read-only tools), `interop/a2a_server.py` (a2a-sdk, `product-questions` skill), compose profile `interop`, contract tests | MCP client lists the 3 tools and gets fixture results; unauthenticated calls rejected; A2A client fetches agent card and completes a task; no core module imports `interop` |

## 18. Definition of done
- [ ] **Core v1:** every acceptance check for M0–M9 in §17 passes (v1.1 is done when its row passes too); `make check` green; coverage gates met.
- [ ] `tests/unit/test_architecture.py` asserts: no identity argument in any LLM tool schema; every `requires_approval` tool routes through `approval_gate`; no import-time clients/network calls; `.env.example` matches `Settings` 1-to-1; no banned slop filenames or `abc.ABC`.
- [ ] Docs: README (setup, architecture diagram, measured results), `docs/decisions.md`, `docs/ops.md`, `docs/perf.md`, dataset cards.
