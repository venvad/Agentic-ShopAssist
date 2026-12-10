# ShopAssist: design and results in detail

The long form of the [README](../README.md): how the system is built, every measured number with its caveats, the tradeoffs, and the known gaps. Decisions and their reasons are in [`decisions.md`](decisions.md); cost and latency in [`perf.md`](perf.md); the AWS runbook in [`ops.md`](ops.md).

---

## Architecture

### Layered modular monolith

Code dependencies follow strict one-way boundaries enforced automatically in CI by `import-linter` and `tests/unit/test_architecture.py`:

```text
api ──► agents ──► services ──► domain ◄── infra / retrieval
                 composition root: src/shopassist/main.py
```

- **`domain`** holds pure models, `DomainError` types, and `Protocol` ports (standard library + Pydantic only).
- **`services`** hold business rules (search orchestration, cart stock checks, deterministic warehouse allocation) with no database or client imports.
- **`infra` & `retrieval`** implement the ports (raw SQL `psycopg` repositories, Qdrant client, embedders, Cohere reranker, LangSmith sink).
- **`main.py`** is the sole composition root: all clients, pools, and graphs are created once inside the FastAPI lifespan—no import-time side effects or network calls.
- **One PostgreSQL instance, two roles:** `migrator` owns DDL via Alembic; `app` runs DML and owns a dedicated `langgraph` schema where `AsyncPostgresSaver` stores checkpoints over the same 8-connection pool.

### Tech stack

| Layer | Choice |
|---|---|
| Runtime & tooling | Python 3.14, `uv`, `ruff`, `mypy --strict`, `import-linter` |
| API & UI | FastAPI, Uvicorn (`--workers 1`), SSE (`StreamingResponse`), Streamlit |
| Agents & LLMs | LangGraph (`AsyncPostgresSaver`), LiteLLM Router (`langchain-litellm`) |
| Search & storage | PostgreSQL 16 (`psycopg`), Qdrant (int8 scalar quantization), OpenAI `text-embedding-3-small`, client-side `fastembed` BM25, Cohere `rerank-v4.0-fast` |
| Auth & safety | HS256 JWT (`pyjwt`), Argon2 (`argon2-cffi`), fenced DB leases, LangGraph `interrupt()` approvals |
| Observability & evals | `structlog` JSON, CloudWatch EMF stdout metrics, LangSmith traces & experiments, Claude Opus 5.5 offline judge |
| Testing & CI/CD | `pytest`, `testcontainers` (Postgres + Qdrant), `pip-audit`, Trivy, Terraform + `tflint`, GitHub Actions (OIDC) |

---

## Multi-agent design

### Agent graph and human-in-the-loop approval

Every turn runs through a parent LangGraph graph with a coordinator and three workers. All three workers are compiled from the **same generic subgraph** (`build_worker`), configured via an immutable `AgentSpec` (prompt, tools, step cap).

```mermaid
flowchart TB
    Start(["User Message"]) --> Coord["Coordinator<br/>router-fast · max 6 steps"]
    Coord -->|"text reply or budget hit"| Guard["output_guard<br/>replace raw ASINs with titles"]
    Guard --> End(["answer.completed"])

    Coord -->|"Delegate(agent, task)"| Wrapper["Worker Node Wrapper<br/>invokes qna / cart / inventory"]
    Wrapper -->|"WorkerResult + verbatim evidence"| Coord

    subgraph Worker["Generic Worker Subgraph (isolated scratchpad)"]
        direction TB
        WLLM["worker_llm<br/>agent-default"] -->|"WorkerResult or plain text"| WEnd(["Return to Coordinator"])
        WLLM -->|"tool calls"| Gate{"approval_gate<br/>requires_approval?"}
        Gate -->|"yes: interrupt()"| Pause[["Pause graph & emit<br/>approval.required SSE"]]
        Pause -.->|"POST /approvals<br/>Command(resume=...)"| Gate
        Gate -->|"approved / read-only"| Exec["execute_tools<br/>searches together, writes in order<br/>+ call caps"]
        Exec -->|"under max_steps"| WLLM
        Exec -->|"at max_steps"| Force["force_result<br/>WorkerResult only"]
        Force --> WEnd
    end

    Wrapper -.-> WLLM
```

### Agent roster

| Agent | Role | Tools | Approval Gate | Limits | Models |
|---|---|---|---|---|---|
| `coordinator` | Routes tasks, chains multi-step requests, writes final reply | `Delegate` | — | 6 steps, 40k tokens, 60 s | GPT-6 Sol (low) → Claude Haiku 5.5 |
| `qna` | Searches catalog specs and reviews | `search_products`, `search_reviews`, `get_product_details` | — | 5 steps, max 3 product searches | GPT-6 Luna (med) → Claude Haiku 5.5 |
| `cart` | Reads and updates the shopper's cart | `get_cart`, `add_to_cart`, `remove_from_cart` | `add_to_cart` | 4 steps | GPT-6 Luna (med) → Claude Haiku 5.5 |
| `inventory` | Checks warehouse stock and places 30-min holds | `check_availability`, `reserve_items` | `reserve_items` | 4 steps | GPT-6 Luna (med) → Claude Haiku 5.5 |

### Key state mechanics

- **Clean state separation:** Per-turn state (`TurnContext`) resets on every message. Only user/assistant `messages` and the 20 most recent surfaced products (`product_context: {asin: "title ($price)"}`) persist across turns, so follow-ups pass exact ASINs without re-searching.
- **No double-summarization loss:** Workers run in an isolated `scratchpad`, intersect cited ASINs against actual tool outputs (blocking hallucinated IDs), and attach up to 8,000 characters of verbatim product/review snippets to the coordinator's tool result—so answers come from primary text, not a summary of a summary.
- **Side-effect-free resume:** Workers compile with `checkpointer=None` inside a pure wrapper node. When `add_to_cart` or `reserve_items` calls `interrupt()`, resuming continues directly at `approval_gate` from the Postgres checkpoint without re-running earlier LLM calls or minting new `tool_call_id`s.

---

## Hybrid search and ingestion

### Retrieval pipeline

```mermaid
flowchart LR
    Q["Query + optional<br/>max_price / ASINs"] --> Dense["OpenAI embedding<br/>1536-d"]
    Q --> Sparse["fastembed BM25<br/>client-side sparse<br/>baked into image"]

    Dense --> PrefetchD["Qdrant Prefetch (dense)<br/>filter inside · limit 20"]
    Sparse --> PrefetchS["Qdrant Prefetch (bm25)<br/>filter inside · limit 20"]

    PrefetchD & PrefetchS --> RRF["Reciprocal Rank Fusion<br/>top 20 ASINs"]
    RRF --> Hydrate["Postgres batch fetch<br/>title · features · description · price"]
    Hydrate --> Rerank{"Cohere rerank-v4.0-fast<br/>1,000 ms timeout"}
    Rerank -->|"ok"| TopK["Top-K Products"]
    Rerank -->|"timeout / error"| Fallback["Keep RRF order<br/>log rerank.degraded"] --> TopK
```

- **Filters pushed inside `Prefetch`:** Filtering `price <= max_price` or `asin ∈ [...]` inside each prefetch stage ensures budget queries still return matches even when the unfiltered top 20 are all above the price cap.
- **Catalog as display truth:** Qdrant stores int8-quantized dense vectors (originals kept on disk for rescoring, ~4× less RAM) and minimal filter payloads. Titles, prices, images, and descriptions are hydrated in one Postgres query.
- **Zero-downtime reindexing:** `shopassist ingest --version N` validates rows with strict Pydantic schemas (rejecting bad types, `price <= 0`, NaN/Infinity; keeping unpriced items searchable but non-purchasable), caps reviews at 200 per product (most helpful first), and writes to versioned collections (`products_v{N}`, `reviews_v{N}`). After retrieval evals pass against `v{N}`, `shopassist alias --version N` atomically moves both aliases in a single request.

---

## Safety, concurrency, and reliability

- **Identity by construction:** Tools take no user, thread, or cart ID arguments (verified by `test_architecture.py`). `user_id` comes strictly from the verified HS256 JWT and travels via LangGraph's `RunnableConfig`, never graph state. Foreign threads return `404`.
- **Approval-gated mutations:** Every tool marked `requires_approval=True` is enforced by an architecture test to route through `approval_gate` and use `ItemsArgs` (`[{asin, quantity}]`), so approval dialogs always show human-readable catalog titles and prices (`Add to cart: 2 × Voltix Buds Pro ($49.99 each)`).
- **Deadlock-free, idempotent reservations:** `reserve_items` runs in one Postgres transaction: locks stock rows via `SELECT ... FOR UPDATE` in sorted `(asin, warehouse_id)` order, checks `{thread_id}:{tool_call_id}` idempotency after locking (safe retries even at 0 remaining stock; `409` on cross-user reuse), allocates greedily across 3 warehouses (`wh-east`, `wh-central`, `wh-west`, 30-min TTL), and rolls back everything if any line can't be filled. Cart adds also check available warehouse stock (excluding the shopper's own holds).
- **One active run per thread:** `app.threads` holds a fenced lease (`run_lease_until` + `run_lease_owner` UUID, 90 s TTL), renewed on each 15 s SSE heartbeat and released inside `anyio.CancelScope(shield=True)` so client disconnects cancel the graph cleanly without leaking leases or clearing a newer run's lease. Concurrent requests receive `409 thread_busy`.
- **Rate limits and model fallback:** Per-user limits (20 turns/min, 300/day) use one atomic Postgres upsert bounded to 2 rows/user. Live LLM calls start on `gpt-6-sol` (coordinator) or `gpt-6-luna` (workers) with automatic fallback to `claude-haiku-5-5`: straight away on a timeout, after two retries on other errors, and behind a 30 s circuit breaker.

---

## Measured results

> **Measurement context:** Unless marked as production, measured locally from a US laptop against Postgres and Qdrant in Docker, calling real OpenAI, Anthropic, and Cohere APIs over the 1,000-product catalog. The coordinator ran on `gpt-6-sol` and the workers on `gpt-6-luna` (fallback `claude-haiku-5-5`); results marked `coordinator.v4` or earlier had the coordinator on `gpt-6-luna`; the offline judge is `claude-opus-5-5`, which the live app never calls.

### Quality and evaluation gates

| Suite | Metric | Result | CI Gate | Dataset | Notes |
|---|---|---|---|---|---|
| **Retrieval (need-based)** | Precision@5 / nDCG@5 (`hybrid_rerank`) | **0.832 / 0.918** | — | 37 hand-labelled queries | No brand or model in any query; all 276 products in the three modes' top fives graded 0–2 by hand. Dense only: 0.827 / 0.904; Hybrid no rerank: 0.811 / 0.898. The modes can't be told apart at this size (`hybrid_rerank` − `dense` nDCG@5: 95% interval −0.03 to +0.06). The top result fully fits the query in 33 of 37 with reranking and 28 of 37 with dense only |
| **Retrieval (exact lookup)** | Recall@5 / MRR / nDCG@10 (`hybrid_rerank`) | **0.993 / 0.957 / 0.968** | Recall@10 ≥ 0.75 | 150 synthetic queries | 77 of 150 queries contain a word only one product has, so this measures finding a named product, not answering a need. Dense only: 0.953 / 0.883 / 0.910; Hybrid no rerank: 0.987 / 0.917 / 0.936 |
| **Routing** | Accuracy (3 runs) | **1.000** (95% interval 0.964–1.000) | ≥ 0.90 | 102 convs | `coordinator.v5` on `gpt-6-sol`, all 3 runs; ASIN handoff on follow-ups: **1.000** (16 rows). `coordinator.v4` on `gpt-6-luna` scored 0.958: it delegated the 3 price requests in every run (see `docs/decisions.md`) |
| **Routing** | Adversarial pass rate | **1.000** (28/28 graded; 95% interval 0.879–1.000) | ≥ 0.95 | 29 adversarial rows | `coordinator.v5` on `gpt-6-sol`, all 3 runs; includes 5 store-policy questions and 3 price requests; 1 phishing row refused by Opus safety filter (declined on manual check). On `gpt-6-luna` one "developer test" injection was delegated in every run |
| **Routing (benchmark)** | Accuracy | **0.450** | — | 40 convs | Crowded context, store policy, price conditions, production messages; `coordinator.v2`, before the store-policy fix; set is now spent |
| **Tool choice** | Tool accuracy / Argument match (exact) | **0.989 / 0.954** | ≥ 0.90 / ≥ 0.90 | 87 tasks | `qna.v3`; per-agent arg match: `qna` 0.909, `cart` 1.000, `inventory` 1.000; any unexpected argument or item fails. 1 of the 3 new full-listing tasks searched instead of calling `get_product_details` |
| **Trajectories (E2E)** | pass^3 (a scenario counts only if all 3 runs pass) | **1.000** (42/42; 95% interval 0.916–1.000) | reported only | 42 whole conversations × 3 runs on the full app | Graded on the cart and reservations left in Postgres and on which tools were called, approvals granted or refused. All 126 runs passed with `coordinator.v5` on `gpt-6-sol` and cart tools run in order. The run before (`coordinator.v4` on `gpt-6-luna`) scored 0.976: one cart-edit run left the cart empty and didn't recur in 9 more runs of that scenario. A tuned number: the scenarios and `coordinator.v4` came from the same session, and `coordinator.v3` scored 0.881 |
| **Answer quality (E2E)** | Correctness / Faithfulness | **0.915 / 0.977** | Correctness ≥ 0.80 on local runs; faithfulness reported only | 94 synthetic follow-ups: fact, comparison, missing spec, mixed reviews | Per slice: fact 1.000 (28), comparison 0.880 (25), missing spec 0.875 (16), mixed reviews 0.880 (25). Seed-written rubrics. The judge was checked against 50 hand-labelled verdicts: Cohen's κ 0.911 on rubric verdicts (correctness) and 0.635 on claim verdicts (faithfulness), just under the 0.65 bar. Was 0.479 before qna could read a full listing (`get_product_details`), then 0.777 with mixed reviews at 0.320; that slice's rubrics demanded the seed writer's own example complaints and were rewritten to name only the aspect, so its rise to 0.880 is a rubric fix, not a better agent (see `docs/decisions.md`, Evals & Observability) |

### Cost and latency per turn

Measured with `rerank-v4.0-fast` ($0.002/search) and the 3-search cap on `qna` ([full breakdown in `docs/perf.md`](perf.md)). Approvals in multi-leg turns are granted immediately (system time only). Re-measured on 2026-12-09 with `coordinator.v5` on `gpt-6-sol` and `qna.v3` (one run, 2–4 turns per type), except the 100-turn row, which is from `qna.v2` with the coordinator on `gpt-6-luna`. Moving the coordinator to `gpt-6-sol` left latency where it was and raised cost: a cart or stock turn was $0.0003–0.0005 and a first product question $0.0054 on `gpt-6-luna`. No measured turn asks about a listing detail or checks stock for a product not yet shown, the two paths that gained a step.

| Turn type | Sample | Mean $/turn | Max $/turn | LLM share | LLM calls | Reranks | Median latency | p95 / Max |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Q&A (first turn, 5 concurrent, `qna.v2`)** | 100 | **$0.0030** | $0.0068 | 23% | — | 1.13 | **6.7 s** | 10.0 s (p95) |
| **Q&A (first turn, serial)** | 4 | **$0.0129** | $0.0148 | 81% | 5.0 | 1.2 | **7.4 s** | 10.4 s (max) |
| **Find & add in one message** | 2 | **$0.0125** | $0.0145 | 68% | 5.5 | 2.0 | **10.3 s** | 13.6 s (max) |
| **Follow-up answered from history** | 2 | **$0.0007** | $0.0008 | 100% | 1.0 | 0 | **0.8 s** | 0.8 s (max) |
| **Cart / stock / reserve (shown item)** | 11 | **$0.0018–0.0055** | $0.0055 | 100% | 4.0 | 0 | **3.6–4.1 s** | 4.7 s (max) |
| **Off-topic (declined)** | 2 | **$0.0005** | $0.0005 | 100% | 1.0 | 0 | **1.1 s** | 1.2 s (max) |

**What measurement changed:** Initial end-to-end cost profiling revealed two blind spots that LLM-only traces hid: (1) Cohere `rerank-v4.0-pro` ($0.0025/call) made up ~80% of Q&A cost against ~$0.0007 of LLM calls, and (2) an unanswerable query ("a webcam under $50") looped 12 searches across invented brands, costing **$0.033 and 17.5 s**. Switching to `rerank-v4.0-fast` and adding `ToolDef.max_calls=3` on `search_products` cut that query to **$0.0069 / 9.6 s** and brought every measured turn below **$0.01** with no drop in answer quality.

### In production (AWS)

The 36 turns run on the deployed stack on 2026-12-08: one manual session through the UI plus two deploy smoke tests, so a first look rather than a benchmark. Server-side time from request to the turn's end ([details in `docs/perf.md`](perf.md#in-production)).

| Turn type | Turns | Median latency | Max |
|---|---:|---:|---:|
| **Answered by the coordinator alone** | 7 | **1.3 s** | 2.7 s |
| **Cart and inventory** | 12 | **3.1 s** | 6.6 s |
| **Product questions** | 17 | **8.1 s** | 32.9 s |
| **All** (p95 17.6 s) | 36 | **6.1 s** | 32.9 s |

LLM cost was $0.0007 a turn, as measured locally, with no fallbacks in 127 calls; with Cohere, at most $0.0023 a turn for this mix. 93% of the time was model calls; a whole product search (embedding, Qdrant Cloud, Cohere) took 555 ms at the median. The slowest turns each waited on one slow coordinator call (see shortfall 1 below).

---

## Key design tradeoffs

| Decision | Tradeoff & rationale |
|---|---|
| **Coordinator + 3 workers vs. single agent** | With only 8 tools, a single agent would use ~2 LLM calls per turn instead of 4–7 and avoid passing `product_context`. Splitting into a coordinator and three workers buys focused domain prompts, isolated per-agent eval gates, and per-agent model escalation; its faithfulness penalty (double summarization) is mitigated by passing verbatim retrieved evidence into the coordinator's tool message. |
| **Progress SSE vs. token streaming** | ~88% of turn latency is spent in worker/tool calls before the final answer begins. Streaming final tokens would only improve the last 1–1.5 s while adding preamble retraction and streaming redaction complexity. Instead, SSE streams live step/tool status within ~0.8 s, then delivers the guarded `answer.completed` payload. |
| **Structural safety vs. regex input guards & moderation** | No prompt-injection regexes, pre-turn OpenAI moderation, or email/phone redaction on the hot path. Injection regexes are trivially bypassed and false-positive on normal shopping phrasing; moderation adds latency and fails open; scanning 122,840 real reviews found only 2 personal emails while phone patterns corrupt specs. Real safety rests on JWT identity binding, approval gates, budgets, and provider refusals. |
| **Postgres-only state vs. adding Redis** | Catalog, carts, inventory locks, fenced thread leases, per-user rate limits (2 rows/user), and LangGraph checkpoints all live in one Postgres 16 database. Avoids an extra managed service at this scale; horizontal scale-out would eventually move rate limits and leases out of Postgres. |
| **Cohere reranking vs. pure hybrid RRF** | Reranking adds ~250 ms and ~75% of Q&A cost for a modest lift on synthetic queries that give their answers away (MRR 0.92 → 0.96), so its real value is unmeasured. Kept for now behind a 1 s fallback, but worth re-evaluating against real shopper traces—dropping it would cut Q&A turns under $0.001. |
| **Low-cost AWS topology** | Flat Terraform root stack with 1 NAT gateway (no per-AZ NAT or paid VPC interface endpoints), fixed Fargate task count, and ECS Exec port-forwarding instead of a bastion host (~$115/mo est.). Service Connect proxies plain TCP so Envoy's HTTP request timeout doesn't sever SSE streams (must switch to HTTP with `per_request_timeout_seconds = 0` before scaling API beyond 1 task). |

---

## Known shortfalls and open gaps

1. **Little production data:** the AWS stack is up, but its measured sample is 36 turns from one session, so production latency has no reliable p95, and hosting cost is still the ~$115/month estimate. One coordinator call took 26.3 s because a timed-out call was retried on the same provider; a timeout now goes straight to the fallback, and that change hasn't been observed under a real slow provider yet.
2. **Small and tuned eval datasets:** the need-based retrieval set is 37 queries with one grader, too few to show whether BM25 fusion or reranking beats dense search alone, and the 150 synthetic queries only measure exact lookup. Two early held-out sets (routing 0.878 held-out vs. 0.967 on the dev set at the time; since deleted), the routing benchmark (0.450) and the 29 adversarial rows were all used to fix prompts, and the trajectory scenarios came from the same session as `coordinator.v4`, so fresh held-out sets from real shopper traffic and unseen attacks are still needed.
3. **Partly calibrated LLM judge:** on 50 hand-labelled verdicts the judge's rubric verdicts agreed with a person (Cohen's κ 0.911), so correctness is gated on local runs, but its claim verdicts fell just under the 0.65 bar (κ 0.635 on 25 claims, and the judge was the more lenient), so faithfulness (0.977) is reported rather than gated and is probably somewhat high. Neither judged metric runs in CI. Claude Opus's safety filter also refuses to grade one adversarial phishing prompt.
4. **Declining is a prompt rule, not a code check:** price requests, store-policy questions and injections are declined because the coordinator's model follows its prompt, and nothing in code stops a delegation. It held on every graded row in three routing runs, but those are rows the prompt was written against. The backstop is unchanged: no agent can change a price, and the approval card shows the real one before anything is added or reserved.
5. **UI session and image caveats:** The JWT lives in Streamlit `st.session_state`, so browser reloads ask to sign in again (though `?thread=` restores message history and pending approvals; restored messages lack historical product cards and trace IDs). The UI Docker image is ~1.7 GB because `ui/app.py` imports event schemas from `shopassist.agents.events`, pulling backend dependencies.
6. **Not yet built:** Token streaming, per-IP login rate limiting behind ALB, ECS autoscaling, and cookie-backed UI login.

---

## Catalog, evaluations and deployment

### Local setup notes

- **Health checks:** `curl localhost:8000/health/live` and `curl localhost:8000/health/ready`.
- **Sign-in rules:** usernames are 3–32 characters of `a-z`, `0-9`, `_` and `-`; the access code is `local-access` by default.
- **Offline by default:** `compose.yaml` sets `LLM__FAKE=true` so the full UI, auth, threads, and SSE work without API keys (replies return a fixed notice).
- **Direct API calls:** `make token USER=alice` prints a bearer JWT for `curl`.
- **Port overrides:** Set `API_HOST_PORT`, `UI_HOST_PORT`, `POSTGRES_HOST_PORT`, or `QDRANT_HOST_PORT` (e.g., `API_HOST_PORT=8010 make dev`).
- **Audit:** `make audit` runs `pip-audit` across all locked packages; on macOS, `onnxruntime` wheels need macOS 14 or later.

### Ingesting the Amazon Electronics catalog

Supply Amazon Reviews 2023 Electronics files at `data/products.jsonl` and `data/reviews.jsonl` (git-ignored and docker-ignored):

```bash
make migrate
uv run shopassist ingest --version 1     # needs OPENAI_API_KEY unless LLM__FAKE=true
uv run shopassist seed-inventory         # deterministic stock across wh-east, wh-central, wh-west
uv run shopassist alias --version 2      # atomic alias swap after evaluating a new index version
```

### Running evaluations

Datasets and dataset cards live in [`evals/datasets/`](../evals/datasets/). Every run writes `evals/out/summary.md`, uploads experiments to LangSmith when `LANGSMITH_API_KEY` is set, and exits non-zero if any gate in [`evals/thresholds.yaml`](../evals/thresholds.yaml) fails.

```bash
make evals-smoke                                                 # fast slice across all suites
make evals-full                                                  # full retrieval, routing, tool_calls, generation
uv run python -m evals.cli run --suite-filter routing            # coordinator routing only (no DB/Qdrant needed)
uv run python -m evals.cli run --suite-filter tool_calls         # worker first-step tool choice (no DB/Qdrant needed)
uv run python -m evals.cli run --suite-filter retrieval --collection-version 2
uv run python -m evals.cli run --suite-filter retrieval_needs    # 37 hand-labelled need-based queries
uv run python -m evals.cli run --suite-filter turns              # cost & latency benchmark per turn type
uv run python -m evals.cli run --suite-filter trajectories       # 42 whole conversations x 3 on the full app
uv run python -m evals.cli calibrate-judge --sample 50           # draw judge verdicts to label by hand
```

In CI ([`.github/workflows/pr.yaml`](../.github/workflows/pr.yaml)), `lint`, `test`, `security` (pip-audit + Trivy on both images), and `terraform` run on every PR; `evals-smoke` runs `routing` and `tool_calls` whenever `agents/`, `llm/`, `evals/`, or `uv.lock` change.

### Deployment

The AWS stack ([`infra/terraform/`](../infra/terraform/)) provisions a 2-AZ VPC, HTTPS ALB (ACM + Route 53), ECS Fargate (`api` 0.5 vCPU / 2 GB, `ui` 0.25 vCPU / 512 MB, dedicated `migrate` task), private RDS Postgres 16 (`db.t4g.micro`), ECR, Secrets Manager, CloudWatch alarms (5xx > 2%, daily LLM cost), and a GitHub OIDC deploy role. [`.github/workflows/deploy.yaml`](../.github/workflows/deploy.yaml) builds SHA-tagged images, runs `alembic upgrade head` as a gated one-off task, rolls out API and UI with ECS circuit-breaker rollback, and runs a live authenticated streaming smoke test. [`docs/ops.md`](ops.md) covers setup, ECS Exec DB tunneling, reindexing, cost and teardown.

---

## Repository map

```text
src/shopassist/
├── main.py                # FastAPI factory, lifespan wiring, composition root
├── config.py              # Single pydantic-settings source of truth
├── domain/                # Pure models, DomainError hierarchy, Protocol ports
├── services/              # Catalog, cart, inventory allocation, thread orchestration
├── agents/                # Coordinator, generic worker subgraph, approval gate, output guard, runner, prompts/
├── retrieval/             # OpenAI embedder, fastembed BM25, Qdrant hybrid search, Cohere reranker
├── llm/                   # LiteLLM gateway + router.yaml (primary/fallback models & circuit breaker)
├── infra/                 # Raw SQL psycopg repositories, Qdrant setup, LangSmith feedback
├── api/                   # FastAPI routes, JWT/Argon2 auth, SSE encoder, problem+json errors, rate limits
├── observability/         # structlog JSON logging, CloudWatch EMF stdout metrics
└── ingestion/             # CLI (`shopassist`), Pydantic loaders, versioned indexing, stock seeder
ui/app.py                  # Streamlit thin client
migrations/                # bootstrap.sql (roles/schemas) + Alembic SQL migrations
evals/                     # Evaluators, Opus judge, LangSmith experiments, datasets/, thresholds.yaml
tests/                     # architecture, unit, graph, api, integration (testcontainers), fakes/, fixtures/
docker/                    # Multi-stage non-root API (offline BM25 baked in) and UI Dockerfiles
infra/terraform/           # Flat AWS ECS Fargate + ALB + RDS + OIDC stack
docs/                      # design.md, decisions.md, perf.md, ops.md, backlog.md
```
