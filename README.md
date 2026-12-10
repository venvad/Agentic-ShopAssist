# ShopAssist: Multi-Agent Backend

A shopping assistant over 1,000 Amazon Electronics products and their reviews. A coordinator agent routes each request to a product Q&A agent, which also checks stock, or to a cart agent, which also reserves it. Product search is hybrid (dense + BM25) with reranking. Every cart addition and stock reservation waits for the shopper's approval.

It runs on AWS (ECS Fargate, RDS, Qdrant Cloud), deployed by its own GitHub Actions pipeline, which migrates, rolls out and smoke-tests each release. All tests run offline with no API keys.

```mermaid
flowchart LR
    Shopper(("Shopper")) --> UI["Streamlit UI<br/>thin client"]
    UI -->|"REST + SSE<br/>JWT auth"| API["FastAPI<br/>rate limits · thread leases"]
    API --> Runner["AgentRunner<br/>60 s timeout · heartbeats"]
    Runner --> Graph["LangGraph<br/>Coordinator + 2 workers"]

    Graph --> Gateway["LiteLLM Router<br/>GPT-6 Sol → Claude Sonnet 5.5<br/>GPT-6 Luna → Claude Haiku 5.5"]
    Graph --> Services["Domain Services<br/>catalog · cart · inventory"]

    Graph -.->|"checkpoints"| PG[("PostgreSQL 16<br/>catalog · carts · stock · leases")]
    Services --> PG
    Services --> Qdrant[("Qdrant<br/>dense + BM25, int8")]
    Services --> Cohere["Cohere Rerank<br/>1 s timeout → RRF fallback"]

    Runner -.->|"traces + feedback"| LS["LangSmith"]
    API -.->|"JSON logs + EMF metrics"| CW["stdout / CloudWatch"]
```

## What's in it

- **Agents:** a LangGraph coordinator and two workers built from one generic worker subgraph. A write tool calls `interrupt()`; the turn resumes from a Postgres checkpoint when the shopper approves, without repeating earlier model calls.
- **Agent harness:** step caps, a cap on searches per task, a token budget and a 60 s timeout per turn, with model fallback (GPT-6 Sol → Claude Sonnet 5.5 for the coordinator, GPT-6 Luna → Claude Haiku 5.5 for the workers) through a LiteLLM router.
- **Retrieval:** Qdrant dense and BM25 prefetch with filters pushed inside, reciprocal rank fusion, then Cohere rerank behind a 1 s timeout that falls back to the fused order.
- **Backend:** FastAPI with SSE progress events and JWT auth. One Postgres holds the catalog, carts, stock, checkpoints, per-user rate limits and a fenced lease that allows one run per thread. Reservations lock stock rows in sorted order and are idempotent per tool call.
- **Structure:** a layered monolith (`api → agents → services → domain`) whose import rules are enforced in CI.
- **Evals:** five suites on real models, from first-step routing to whole conversations graded on the cart and reservations they leave in Postgres. Routing and tool choice gate pull requests.
- **Ops:** Terraform for ECS Fargate, RDS and an ALB; GitHub Actions deploys through OIDC with migrations, rollback and a live smoke test.

## Results

Measured locally against real OpenAI, Anthropic and Cohere APIs. Routing, tool choice, whole conversations and cost and latency were re-run once with the two workers; the answer and search rows were measured with a third `inventory` worker that has since been folded into them. The judge is Claude Opus 5.5, which the app never calls.

| What | Result | Rows | Gate |
|---|---|---|---|
| Routing accuracy | 1.000 | 102 | ≥ 0.90, in CI |
| Injections, off-topic, store-policy and price requests declined | 28 of 28 | 28 | ≥ 0.95, in CI |
| Tool choice: right tool / exact arguments | 0.989 / 0.966 | 87 | ≥ 0.90, in CI |
| Whole conversations passing all 3 runs | 41 of 42 | 42 × 3 | none |
| Answer correctness | 0.915 | 94 | ≥ 0.80, local |
| Answer faithfulness | 0.977 | 94 | none |
| Search: relevant results in the top five / nDCG@5 | 0.832 / 0.918 | 37 | none |

- **Judge check:** on 50 verdicts I labelled by hand, the judge agreed on correctness (Cohen's κ 0.911) but fell just short on faithfulness (κ 0.635 against a 0.65 bar), so faithfulness is reported, not gated.
- **Cost and latency:** a first product question costs about $0.013 and takes about 9 s; a cart or stock action on a product already shown costs $0.002 to $0.006 and takes about 4 s. Most of that is the coordinator's stronger model.
- **Search:** scored on 37 need-based queries that name no brand or model. I graded every product in the three search modes' top fives by hand, 276 in all. Dense search alone scored nDCG@5 0.904 and the full pipeline (BM25 fusion and reranking) 0.918, a gap 37 queries can't confirm. The older synthetic set scores near 1.0, but half its queries contain a word only one product has, so it measures exact lookup.

Every number with its caveats is in [`docs/design.md`](docs/design.md#measured-results), and the open gaps are [listed there too](docs/design.md#known-shortfalls-and-open-gaps).

## Problems that measuring caught

Four problems that showed up only once they were measured, and what each led to.

1. **The agent said "the listing doesn't specify" for specs the listing gave.** Search results showed only the first 200 characters of a listing. A tool that reads the full listing took correctness on fact questions from 0.250 to 0.964.
2. **Reranking was about 80% of the cost of a product question, and one unanswerable query looped through 12 searches** ($0.033, 17.5 s). A cheaper reranker and a cap of 3 searches per task cut that query to $0.0069 and 9.6 s.
3. **A fresh routing benchmark scored 0.450 where the tuned set scored 0.977.** It exposed store-policy questions, which a prompt rule fixed, and price haggling, which no wording fixed on the small model: it read the rule and delegated anyway. The coordinator moved to the stronger model, which follows the same rule every time. The benchmark is marked spent instead of being quoted again.
4. **First-step evals missed bugs that whole conversations caught.** A stock check for a product named but not yet shown went to an agent that could not search; the conversation suite scored 0.881 before the fix. Stock checks now belong to the Q&A agent, which can.

## Run it

Requires [uv](https://docs.astral.sh/uv/) and Docker.

```bash
uv python install 3.14
uv sync
make check   # lint, import rules, mypy --strict, and the full offline test suite
make dev     # Postgres, Qdrant, the API on :8000 and the UI on :8501
make seed    # migrations, 30 synthetic products, warehouse stock
```

Open http://localhost:8501 and sign in with any username, a password of 8 or more characters, and the access code `local-access`. The first sign-in registers the user.

The stack runs offline by default with a fake model. For live agents, copy [`.env.example`](.env.example) to `.env`, set `LLM__FAKE=false` and the three API keys, then ingest the real catalog as described in [`docs/design.md`](docs/design.md#catalog-evaluations-and-deployment).

## Docs

- [`docs/design.md`](docs/design.md): architecture, agent graph, retrieval pipeline, safety, all results, tradeoffs
- [`docs/decisions.md`](docs/decisions.md): each decision and why
- [`docs/perf.md`](docs/perf.md): cost and latency per turn
- [`docs/ops.md`](docs/ops.md): AWS setup, deploy and teardown
- [`docs/backlog.md`](docs/backlog.md): planned work
