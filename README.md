# ShopAssist: Multi-Agent Backend

[![deploy](https://github.com/venvad/Agentic-ShopAssist/actions/workflows/deploy.yaml/badge.svg?branch=main)](https://github.com/venvad/Agentic-ShopAssist/actions/workflows/deploy.yaml)

A shopping assistant over 1,000 Amazon Electronics products and 55,000+ indexed reviews, with generated stock in three warehouses (the dataset has no inventory). A coordinator agent routes each request to a product Q&A agent (which also checks stock) or to a cart agent (which also reserves stock). Product search is hybrid (dense + BM25) with reranking, and every cart addition or stock reservation waits for the shopper's approval.

It runs on AWS (ECS Fargate, RDS) with Qdrant Cloud for vector search, and deploys via GitHub Actions. All tests run offline with no API keys.

```mermaid
%%{init: {"flowchart": {"nodeSpacing": 25, "rankSpacing": 30, "padding": 6}}}%%
flowchart LR
    Shopper(("Shopper")) -->|"HTTPS"| ALB

    subgraph AWS["AWS (deployed via GitHub Actions)"]
        ALB["ALB<br/>TLS via ACM"] --> UI["Streamlit UI<br/>ECS Fargate"]
        UI -->|"REST + SSE<br/>JWT"| Routes

        subgraph APIC["FastAPI container · ECS Fargate"]
            Routes["Routes + AgentRunner<br/>rate limits · thread leases<br/>60 s turn timeout"] --> Graph["LangGraph<br/>Coordinator + 2 workers"]
            Graph --> Services["Domain Services<br/>catalog · cart · inventory<br/>BM25 query encoding"]
            Graph --> Router["LiteLLM Router<br/>model fallback"]
        end

        PG[("RDS PostgreSQL 16<br/>catalog · carts · stock · leases")] <-.->|"checkpoints"| Graph
        PG <--> Routes
        PG <--> Services
        Routes -.->|"logs · metrics"| CW["CloudWatch<br/>alarms"]
    end

    LLMs["OpenAI · Anthropic<br/>GPT-6 Sol → Claude Sonnet 5.5<br/>GPT-6 Luna → Claude Haiku 5.5"]
    Embed["OpenAI Embeddings<br/>query vectors"]
    Qdrant[("Qdrant Cloud<br/>dense + BM25, int8")]
    Cohere["Cohere Rerank"]
    LS["LangSmith"]

    Router --> LLMs
    Services --> Embed
    Services --> Qdrant
    Services -->|"1 s timeout<br/>→ RRF fallback"| Cohere
    Routes -.->|"traces · feedback"| LS
```

## What's in it

- **Agents:** A LangGraph coordinator and two workers built from one generic worker subgraph. Cart additions and stock reservations pause at an approval gate via `interrupt()`; once the shopper approves, the turn resumes from a Postgres checkpoint without repeating earlier model calls.
- **Agent harness:** Step caps, a cap of 3 product searches per task, a token budget and a 60 s turn timeout, with model fallback (GPT-6 Sol → Claude Sonnet 5.5 for the coordinator, GPT-6 Luna → Claude Haiku 5.5 for the workers) through a LiteLLM router.
- **Retrieval:** Qdrant dense and BM25 prefetch with filters pushed inside, reciprocal rank fusion, then Cohere rerank behind a 1 s timeout that falls back to the fused order.
- **Backend:** FastAPI with SSE progress events and JWT auth. One Postgres holds the catalog, carts, stock, checkpoints, per-user rate limits and a fenced lease that allows one active run per thread. Reservations lock stock rows in sorted order to avoid deadlocks and are idempotent per tool call.
- **Structure:** A layered monolith (`api → agents → services → domain`) whose import rules are enforced in CI.
- **Evals:** Five evaluation suites on live APIs, from first-step routing to whole conversations graded on the cart and reservations left in Postgres. Routing and tool-choice smoke suites gate pull requests.
- **Ops:** Terraform for ECS Fargate, RDS and an ALB; GitHub Actions deploys through OIDC with database migrations, automatic rollback and a live smoke test.

## Results

Measured locally against live OpenAI, Anthropic and Cohere APIs. Answer quality averages two runs (correctness 0.862 and 0.894); search is scored directly against the index, without the agents. The judge is Claude Opus 5.5, which the live app never calls.

| What | Result | Rows | Gate |
|---|---|---|---|
| Routing accuracy | 1.000 | 102 | ≥ 0.90, in CI |
| Injections, off-topic, store-policy and price requests declined | 28 of 28 | 28 | ≥ 0.95, in CI |
| Tool choice: right tool / exact arguments | 0.989 / 0.966 | 87 | ≥ 0.90, in CI (60-row smoke) |
| Whole conversations passing all 3 runs | 42 of 42 | 42 × 3 | none |
| Answer correctness | 0.878 | 94 × 2 | ≥ 0.80, local |
| Answer faithfulness | 0.972 | 94 × 2 | none |
| Search: relevant results in the top five / nDCG@5 | 0.832 / 0.918 | 37 | none |

- **Judge check:** On 50 verdicts labeled by hand, the judge agreed on correctness (Cohen's κ 0.911) but fell just short on faithfulness (κ 0.635 against a 0.65 bar), so faithfulness is reported rather than gated.
- **Cost and latency:** A first product question costs about $0.013 and takes about 9 s; a cart or stock action on a product already shown costs $0.002 to $0.006 and takes about 4 s. Most of that cost is the coordinator's stronger model.
- **Search:** Scored on 37 need-based queries that name no brand or model, with all 276 products across the three search modes' top fives graded by hand. Dense search alone scored nDCG@5 0.904 vs. 0.918 for the full pipeline (BM25 fusion and reranking), a gap 37 queries can't confirm. The older synthetic set scores near 1.0, but half its queries contain a word only one product has, so it measures exact lookup.

Every number with its caveats is in [`docs/design.md`](docs/design.md#measured-results), and the open gaps are [listed there too](docs/design.md#known-shortfalls-and-open-gaps).

## Problems that measuring caught

Four problems that showed up only once they were measured, and what each led to.

1. **The agent said "the listing doesn't specify" for specs the listing gave.** Search results showed only the first 200 characters of a listing. Adding a tool to read full listings (`get_product_details`) took correctness on fact questions from 0.250 to 0.964.
2. **Reranking made up about 80% of a product question's cost (before the coordinator model upgrade), and one unanswerable query looped through 12 searches** ($0.033, 17.5 s). A cheaper reranker and a cap of 3 searches per task cut that query to $0.0069 and 9.6 s.
3. **A fresh routing benchmark scored 0.450 where the tuned set scored 0.977.** It exposed store-policy questions (fixed by a prompt rule) and price haggling, which no wording fixed on the small model: it read the rule and delegated anyway. Moving the coordinator to the stronger model made it follow the rule every time. That benchmark is marked spent instead of being re-quoted.
4. **First-step evals missed bugs that whole conversations caught.** Stock checks used to live on a separate `inventory` agent that could not search, so checking stock for a product not yet shown failed (the conversation suite scored 0.881 before the fix). Fixing the routing, and later folding `inventory` into `qna` (reads) and `cart` (reservations), removed that handoff altogether.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv python install 3.14
uv sync
make check   # lint, import rules, mypy --strict, and the full offline test suite
make dev     # starts Postgres, Qdrant, API (:8000) and UI (:8501) in the foreground
make seed    # in another terminal: migrations, 30 synthetic products, warehouse stock
```

Open http://localhost:8501 and sign in with any lowercase username (`a-z`, `0-9`, `_` or `-`, 3–32 chars), a password of 8 or more characters, and the access code `local-access`. The first sign-in registers the user.

The stack runs offline by default with a fake model. For live agents, copy [`.env.example`](.env.example) to `.env` (which already sets `LLM__FAKE=false`), add the three API keys, and ingest the real catalog as described in [`docs/design.md`](docs/design.md#catalog-evaluations-and-deployment).

## Docs

- [`docs/design.md`](docs/design.md): architecture, agent graph, retrieval pipeline, safety, all results, tradeoffs
- [`docs/decisions.md`](docs/decisions.md): each decision and why
- [`docs/perf.md`](docs/perf.md): cost and latency per turn
- [`docs/ops.md`](docs/ops.md): AWS setup, deploy and teardown
- [`docs/backlog.md`](docs/backlog.md): planned work
