# shopping-assistant

A multi-agent shopping assistant over an Amazon Electronics catalog (1,000 products and their reviews). A coordinator agent delegates to product Q&A, cart and inventory agents; search is hybrid (dense + BM25, reranked); every cart or stock change waits for the shopper's approval; and quality is measured by eval suites that gate pull requests.

The build spec is [`docs/spec.md`](docs/spec.md). Where the code departs from it, and why, is recorded in [`docs/decisions.md`](docs/decisions.md).

## How it works

```mermaid
flowchart LR
    UI["Streamlit UI"] -->|"REST + SSE"| API["FastAPI<br/>JWT auth · one run per thread · rate limits"]
    API --> Runner["AgentRunner<br/>graph updates → SSE events"]
    Runner --> Coordinator
    subgraph Graph["LangGraph turn, checkpointed in Postgres"]
        Coordinator["coordinator"] -->|Delegate| QnA["qna worker"]
        Coordinator -->|Delegate| Cart["cart worker"]
        Coordinator -->|Delegate| Inventory["inventory worker"]
        Cart -.->|add_to_cart| Approval{{"shopper approval<br/>(interrupt / resume)"}}
        Inventory -.->|reserve_items| Approval
    end
    Graph --> LLM["LiteLLM router<br/>GPT-6 Luna → Claude Haiku 5.5"]
    QnA & Cart & Inventory --> Services["services"]
    Services --> Postgres[("Postgres<br/>catalog · carts · stock")]
    Services --> Qdrant[("Qdrant<br/>dense + BM25, RRF")]
    Services --> Cohere["Cohere rerank"]
```

- **Layers:** `api → agents → services → domain ← infra`, enforced by import-linter. `main.py` is the only module that wires concrete clients into the domain's ports.
- **Agents:** one generic worker subgraph, configured per agent by an `AgentSpec` (prompt, tools, step limit, model group). The coordinator only routes and answers; workers return a structured `WorkerResult`.
- **Safety by construction:** tools take the shopper from the signed-in token, never from model arguments; `add_to_cart` and `reserve_items` pause the graph until the shopper approves; prices come from the catalog, never the model; reservations are one transaction with idempotency keys.
- **Search:** OpenAI embeddings and fastembed BM25 in Qdrant, fused with Reciprocal Rank Fusion, then reranked by Cohere, which falls back to the fused order after 1 s.
- **Models:** every live call starts on the cheapest tier, with a second provider as fallback (`llm/router.yaml`). Turns have step, token and time budgets.
- **Observability:** JSON logs, CloudWatch metrics as EMF lines, LangSmith traces with shopper feedback attached.
- **Deployment:** Docker images, a Terraform stack for ECS Fargate behind an HTTPS ALB with RDS, and a GitHub Actions deploy via OIDC ([`docs/ops.md`](docs/ops.md)). Not deployed yet.

## Measured results

Every number here was measured locally: from a laptop in the US, against Postgres and Qdrant in Docker, calling the real model APIs. The app isn't deployed, so none of them are production numbers. Each row was measured with the code and setup of the milestone named in it; the linked notes give the details. Models are Tier 1 (GPT-6 Luna, with Claude Haiku 5.5 as fallback); the judge is Claude Opus 5.5, which the app never calls. Rows from M2–M7 measure parts M9 didn't change, such as retrieval with the current reranker.

| What | Result | Data | Measured | Source |
|---|---|---|---|---|
| Retrieval | recall@5 0.993, MRR 0.957 with Cohere `rerank-v4.0-fast` (0.987 and 0.92 without reranking) | 150 synthetic queries | M2 | [decisions](docs/decisions.md#m2) |
| Routing | accuracy 0.977 (mean of 3 runs); all 20 graded adversarial prompts declined in 2 of 3 runs, 19 in the third | 86 conversations, 21 adversarial | M9 | [decisions](docs/decisions.md#m9) |
| Routing, held out | accuracy 0.878 (mean of 3 runs), before later prompt fixes | 60 conversations | M4 | [decisions](docs/decisions.md#m4) |
| Tool choice | right tool 1.000; right arguments 0.975 (qna 0.951, cart and inventory 1.000) | 81 tasks | M9 | [decisions](docs/decisions.md#m9) |
| Tool choice, held out | argument match 0.933 (qna), 0.978 (cart), 0.933 (inventory), before later prompt fixes | 45 tasks | M4 | [decisions](docs/decisions.md#m4) |
| Answers | right product shown 0.970; faithfulness 0.942 | 100 synthetic questions | M9 | [decisions](docs/decisions.md#m9) |
| Cost per Q&A turn | $0.0030 mean, $0.0049 p95, $0.0068 max: $0.0007 of LLM calls plus 1.13 Cohere reranks at $0.002 | the same 100 questions | M9 | [perf.md](docs/perf.md) |
| Cost per follow-up turn | $0.0003–0.0006 to add, remove, reserve, check stock or read the cart for a product already shown | 2–3 turns of each kind | M9 | [perf.md](docs/perf.md) |
| Turn time (laptop) | Q&A 6.7 s median, 10.0 s p95, five turns at a time | the same 100 questions | M9 | [perf.md](docs/perf.md) |
| Turn time, one at a time (laptop) | medians: Q&A 7.1 s, follow-ups 3.6–5.0 s, a declined off-topic message 0.7 s | 2–4 turns of each kind | M9 | [perf.md](docs/perf.md) |

**What these don't prove yet.** The query and question sets are synthetic, written by a model from each product's own text, with one right product each, so retrieval scores sit near the ceiling. The held-out sets scored below the dev sets (routing 0.878 against 0.967 when both were measured) and have since been spent on prompt fixes. Faithfulness is graded by a judge that hasn't been checked against human labels, so it is reported, not gated. Reranking is about 75% of a Q&A turn's cost, and its benefit has been measured only on those easy queries. Cost and latency were measured from a laptop, not from AWS.

## Quick start

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv python install 3.14
uv sync
make check   # lint, type check, import contracts, tests (integration tests need Docker)
make audit   # dependency vulnerability audit (a required CI check)
make dev     # Postgres, Qdrant, the API on http://localhost:8000 and the UI on http://localhost:8501
```

Then `curl localhost:8000/health/live` and `curl localhost:8000/health/ready`. With the stack running, `make seed` applies the migrations, loads the synthetic fixtures offline and seeds warehouse stock. If those ports are taken, set `API_HOST_PORT`, `UI_HOST_PORT`, `QDRANT_HOST_PORT` or `POSTGRES_HOST_PORT` (for example `API_HOST_PORT=8010 make dev`).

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
- `turns.jsonl`: 21 short conversations for measuring cost and latency per kind of turn.

An LLM judge (`EVALS__JUDGE_MODEL`, a model the app itself doesn't call) grades what no rule can: whether the replies to adversarial rows decline, and how many of an answer's claims the search results support (faithfulness). With products ingested:

```bash
make evals-full    # every suite on all rows: retrieval modes + rerank latency, routing, tool_calls per agent, generation
make evals-smoke   # the first rows of every suite (all routing rows)
uv run python -m evals.cli run --suite-filter retrieval --collection-version 2   # score products_v2 before moving the alias
uv run python -m evals.cli run --suite-filter routing                            # score coordinator routing only (no DB/Qdrant needed)
uv run python -m evals.cli run --suite-filter tool_calls                         # score first-step tool choice only (no DB/Qdrant needed)
uv run python -m evals.cli run --suite-filter generation                         # whole-app answers, checked by the judge
uv run python -m evals.cli run --suite-filter turns                              # cost and latency per kind of turn (docs/perf.md)
uv run python -m evals.cli generate-seed --rows 150                              # redraft retrieval.jsonl with EVALS__SEED_MODEL
uv run python -m evals.cli generate-seed --kind generation                       # redraft generation.jsonl
```

Every run writes `evals/out/summary.md` and exits 1 if a metric falls below its minimum in [`evals/thresholds.yaml`](evals/thresholds.yaml). Faithfulness is reported but not gated. With `LANGSMITH_API_KEY` set, each model suite is also uploaded as a LangSmith experiment. The `evals-smoke` CI job runs the routing and tool_calls smoke suites on pull requests that change the agents, the LLM gateway or the evals.

Real runs need `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` (also the judge's key), and `COHERE_API_KEY`. With `LLM__FAKE=true`, retrieval runs offline (`hybrid_rerank` equals `hybrid`) and the model suites are skipped. The results are summarized under [Measured results](#measured-results).
