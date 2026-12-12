# ShopAssist architecture

ShopAssist answers questions about a fixed electronics catalog, updates a shopper’s cart and holds stock for 30 minutes. It cannot take payment or place orders.

For setup, jump to [running locally](#catalog-evaluations-and-deployment). For the reasons behind the implementation, see [architecture decisions](decisions.md).

## Architecture

```mermaid
flowchart LR
    Browser --> UI[Streamlit]
    UI -->|HTTP and SSE| API[FastAPI]
    API --> Graph[LangGraph]
    Graph --> Router[LiteLLM]
    Router --> OpenAI
    Router --> Anthropic
    Graph --> Tools[Catalog, cart and inventory]
    Tools --> PG[(Postgres)]
    Tools --> Search[Hybrid search]
    Search --> Q[(Qdrant)]
    Search --> Cohere
    Search --> OpenAI
    Graph -->|Checkpoints| PG
    API -->|Users, threads and limits| PG
```

[main.py](../src/shopassist/main.py) creates the API’s clients, database pool and graph during FastAPI startup. The Streamlit server calls the API. Both use the same [event schema](../src/shopassist/agents/events.py).

The [domain](../src/shopassist/domain/) defines records, allocation rules and storage interfaces. [Services](../src/shopassist/services/) handle catalog queries, cart changes and thread ownership. [Repositories](../src/shopassist/infra/repositories/) own SQL and transactions. [Retrieval](../src/shopassist/retrieval/) integrates the search providers. Import checks enforce these boundaries in CI.

## A turn from search to approval

Suppose the shopper asks, “Find two pairs of earbuds under $80 each and add them to my cart.”

1. FastAPI verifies the bearer token, checks thread ownership and acquires a lease. It streams progress as server-sent events (SSE).
2. The coordinator asks `qna` to find matching products. If several fit, it asks the shopper to choose. The thread remembers up to 20 product IDs, titles and prices for follow-ups like “the cheaper one.”
3. Once the shopper has identified a product, the coordinator can pass its exact ID and quantity to `cart`. The model proposes a tool call. The server fetches the current quote and saves the proposal in Postgres before pausing.
4. The UI shows a separate decision for each action. The approval endpoint checks the interrupt and action IDs. A changed quote prompts another decision. A rejected action produces a tool response without executing the write.
5. An approved add verifies prices again inside the transaction. The coordinator receives the outcome and writes the answer. The output guard replaces raw product IDs in prose. `answer.completed` carries the answer, product cards and current cart.

The [runner](../src/shopassist/agents/runner.py) sends progress, approval requests, heartbeats and errors. It sends the answer in one event. Reopening a thread restores saved messages and a pending approval. Historical product cards and feedback controls are session-only.

### Agent responsibilities

| Role | Available calls | Limit per run |
|---|---|---|
| Coordinator | `Delegate` to one worker at a time | 6 steps, last step must answer |
| `qna` | `search_products`, `search_reviews`, `get_product_details`, `check_availability` | 5 tool rounds, up to 3 product searches |
| `cart` | `get_cart`, `add_to_cart`, `remove_from_cart`, `reserve_items` | 4 tool rounds |

[Tool definitions](../src/shopassist/agents/specs.py) set approval labels, concurrency and call limits. Only adds and reservations require approval. Removal takes effect immediately. A cart line does not reserve stock.

Each worker has a private message history. It can cite only product IDs its tools returned. For a completed task, the coordinator receives the report plus up to 8,000 characters of original evidence for those IDs. Failed tasks and requests for clarification carry no search excerpts.

### Search

For a product query, [Qdrant](../src/shopassist/retrieval/hybrid.py) searches a dense OpenAI embedding and a sparse BM25 vector. Each search applies the price filter before selecting 20 candidates. Reciprocal rank fusion combines both lists. Postgres supplies the current listings. Cohere reranks them, with the fused order available if reranking fails.

Review searches use the same two retrieval methods, restricted to the requested product IDs. They skip reranking. A product search shows only the start of a listing. The worker can fetch up to three detailed listings at once and sees a marker where text was cut.

### Failure and concurrency boundaries

| Situation | Server behavior |
|---|---|
| Another shopper requests a thread | Returns 404. Tools take identity from the authenticated request. |
| Two requests target the same thread | A 90-second lease admits one run. The other receives 409. Heartbeats renew the lease during idle periods. |
| A client disconnects | Cancels the graph and waits for cleanup before releasing the lease. |
| An approved write is replayed | The request UUID and tool call ID identify the original operation. Reusing a key for a different order fails. |
| Two shoppers compete for stock | Postgres locks stock rows in a consistent order. A reservation fills every line or none. |
| A provider stalls | The router tries its fallback. A 60-second deadline covers the graph and response reads. A resume gets a new deadline. |
| A tool fails unexpectedly | The stream ends with an error. Known input and business errors go back to the worker. |

## Measured results

The [December 11 evaluation](perf.md) covers 102 routing cases, 87 first-step tool decisions and 42 conversation scenarios. The largest gap was answer quality. The judge accepted 82 of 94 follow-ups, including 13 of 16 questions where a specification was missing.

The [evaluation datasets](../evals/datasets/) cover retrieval, routing, tool arguments, answer quality, multi-turn behavior and cost. [Thresholds](../evals/thresholds.yaml) determine which scores can fail a run.

## Known shortfalls and open gaps

- Prompts guide refusals and handling of untrusted reviews. Code enforces identity, prices and approvals. A prompt cannot guarantee a correct recommendation.
- The development sets influenced prompt changes. The hand-labeled search set covers only 37 queries. Small differences between retrieval modes are inconclusive.
- History trimming limits model input. Stored conversations and checkpoints can still grow.
- Browser reloads require sign-in again. The demo uses a shared access code for registration and login.

See the [backlog](backlog.md) for deferred work.

## Catalog, evaluations and deployment

### Offline fixtures

Install Docker with Compose, Python 3.14 and uv. Run `uv sync --frozen` from the repository root. `make check` runs lint, types and tests with temporary Postgres and Qdrant containers. It needs Docker and no API keys.

With no `.env`, run `make dev`, then `make seed` once in another terminal. This loads 30 synthetic products and offline vectors. The fake model returns a fixed notice. Restart with `make dev` without reseeding. Open [the UI](http://localhost:8501) and register a username and password with the default local access code `local-access`. Check API readiness at [the health endpoint](http://localhost:8000/health/ready).

### Ingesting the Amazon Electronics catalog

1. Stop the fixture stack with `make down` **before** switching environments. This preserves its volumes.
2. For a new setup, copy `.env.example` to `.env` and supply the OpenAI, Anthropic and Cohere keys. Check that `LLM__FAKE=false` and `COMPOSE_PROJECT_NAME=shopassist-live`. The project name gives the live stack separate Postgres and Qdrant volumes. If you already have a live stack, keep its project name to retain its data.
3. Put the Amazon Reviews 2023 Electronics subset in `data/products.jsonl` and `data/reviews.jsonl`. Use UTF-8 JSONL, one object per line, joined by `parent_asin`. Only products with valid reviews enter the index. The loader groups reviews in memory before keeping up to 200 per product, ranked by helpful votes then recency. The measured subset had 1,000 products and 122,840 reviews.
4. Run these commands in the live project. Use `make seed` only on the offline stack.

```bash
docker compose up -d --wait postgres qdrant
make migrate
make ingest VERSION=1
uv run shopassist seed-inventory
make dev
```

The exact subset and its sampling script are absent from this repository. The evaluation labels refer to specific product IDs. A different slice of Electronics can exercise the system, but the checked-in labels will no longer match it.

The first successful build creates both aliases. To return to fixtures, run `make down` in the live project, move the live `.env` aside securely, then run `make dev`.

### Rebuilding the index

Use a fresh version for each attempt. For an existing version 1, build version 2, evaluate it and promote it only if the evaluation passes.

```bash
make ingest VERSION=2 &&
uv run python -m evals.cli run --suite-filter retrieval --collection-version 2 &&
uv run shopassist alias --version 2
```

A rebuild rejects changes to the reviewed product IDs, embedded text or prices. Use separate volumes for a different catalog. Metadata such as ratings updates in Postgres after indexing succeeds. The standalone `ingest --catalog-only` command writes every valid product directly to Postgres, including products without reviews. Use it only for a standalone catalog or metadata updates that leave the index consistent.

### Running evaluations

Run against an isolated copy of the catalog and stock. Conversation and timing suites perform real writes and clean up their temporary shoppers. Concurrent attempts can still compete for units. Live model and search calls incur provider charges.

```bash
make evals-smoke
make evals-full
uv run python -m evals.cli run --suite-filter retrieval_needs
uv run python -m evals.cli run --suite-filter trajectories
uv run python -m evals.cli run --suite-filter turns
```

Both Make targets run retrieval, routing, tool choice and generation. Smoke uses shorter datasets where configured. The extra commands measure hand-labeled searches, conversation outcomes and turn cost separately. Routing and tool choice can run without Postgres or Qdrant.

Each run replaces `evals/out/summary.md`. A selected suite that skips, misses a required score or fails a threshold exits with status 1. A configured `LANGSMITH_API_KEY` enables experiment uploads. Use an empty key to keep results local.

### Deployment

[Pull request checks](../.github/workflows/pr.yaml) cover lint, types, tests, dependencies, image scans and Terraform. For relevant changes in the same repository, CI also runs routing and tool choice if provider keys are available. See [operations](ops.md) for AWS setup, rollouts, reindexing and recovery.
