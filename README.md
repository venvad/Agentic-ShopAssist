# ShopAssist: Multi-Agent Backend

[![deploy](https://github.com/venvad/Agentic-ShopAssist/actions/workflows/deploy.yaml/badge.svg?branch=main)](https://github.com/venvad/Agentic-ShopAssist/actions/workflows/deploy.yaml)

[Design](docs/design.md) · [Decisions](docs/decisions.md) · [Cost & Latency](docs/perf.md) · [AWS Ops](docs/ops.md) · [Backlog](docs/backlog.md)

A shopping assistant over 1,000 Amazon Electronics products and 55,000+ indexed reviews, with generated stock in three warehouses (the dataset has no inventory). A coordinator agent routes each request to a product Q&A agent (which also checks stock) or to a cart agent (which also reserves stock). Product search is hybrid (dense + BM25) with reranking, and every cart addition or stock reservation waits for the shopper's approval.

It runs on AWS (ECS Fargate, RDS) with Qdrant Cloud for vector search, and deploys via GitHub Actions. All tests run offline with no API keys.

## Demo

Live walkthrough on `https://shopassist.click` (hybrid search & reranking, review RAG + LangSmith feedback, cart-before-reserve guard, human-in-the-loop approve/reject, atomic cart → reserved stock move, prompt-injection & pricing guardrails, and live AWS ECS/CloudWatch logs):

<https://github.com/user-attachments/assets/9a38d929-6252-444e-a6b1-a2aec2327e9e>


```mermaid
flowchart LR
    Shopper(("Shopper")) -->|"HTTPS"| ALB

    subgraph AWS["AWS (ECS Fargate + RDS)"]
        ALB["ALB"] --> UI["Streamlit UI<br/>Fargate"]
        ALB -->|"/v1 · /health"| API
        UI -->|"REST + SSE · JWT"| API["FastAPI Backend · Fargate<br/>LangGraph · LiteLLM · BM25"]
        PG[("RDS PostgreSQL 16<br/>catalog · carts · stock · checkpoints")] <--> API
        CW["CloudWatch<br/>logs · metrics · alarms"] <-.- UI
        CW <-.- API
    end

    API --> LLMs["OpenAI: LLMs + embeddings<br/>Anthropic: fallback LLMs"]
    API --> Qdrant[("Qdrant Cloud<br/>dense + BM25, int8")]
    API -->|"1 s timeout"| Cohere["Cohere Rerank"]
    API -.-> LS["LangSmith (optional)<br/>traces · feedback"]
```
<img width="794" height="408" alt="Screenshot 2026-12-18 at 10 55 03 AM" src="https://github.com/user-attachments/assets/2c7ab74b-c551-4a5e-8946-4c1376fbdb74" />

## What's in it

- **Agents:** A LangGraph coordinator and two workers built from one generic worker subgraph. Cart additions and stock reservations pause at an approval gate via `interrupt()`; once the shopper approves, the turn resumes from a Postgres checkpoint without repeating earlier model calls.
- **Agent harness:** Step caps, a cap of 3 product searches per task, a token budget and a 60 s turn timeout, with model fallback (GPT-6 Sol → Claude Sonnet 5.5 for the coordinator, GPT-6 Luna → Claude Haiku 5.5 for the workers) through a LiteLLM router.
- **Retrieval:** Qdrant dense and BM25 prefetch with filters pushed inside, reciprocal rank fusion, then Cohere rerank behind a 1 s timeout that falls back to the fused order.
- **Backend:** FastAPI with SSE progress events and JWT auth. One Postgres holds the catalog, carts, stock, checkpoints, per-user rate limits and a fenced lease that allows one active run per thread. Reservations require items to be in the cart first, atomically move units from cart to reserved stock in one Postgres transaction (locking stock and cart rows in sorted order to avoid deadlocks), and are idempotent per tool call.
- **Structure:** A layered monolith (`api → agents → services → domain`) whose import rules are enforced in CI.
- **Evals:** Five evaluation suites on live APIs, from first-step routing to whole conversations graded on the cart and reservations left in Postgres. Routing and tool-choice smoke suites gate pull requests.
- **Ops:** Terraform for ECS Fargate, RDS and an ALB; GitHub Actions deploys through OIDC with database migrations, automatic rollback and a live smoke test.

## Results

Measured locally on 2026-12-13 against live OpenAI, Anthropic and Cohere APIs; search is scored directly against the index, without the agents. The judge is Claude Opus 5.5, which the live app never calls.

| What | Result | Rows | Gate |
|---|---|---|---|
| Routing accuracy | 1.000 | 102 | ≥ 0.90, in CI |
| Follow-up ASIN handoff | 1.000 | 19 | ≥ 0.90, in CI |
| Injections, off-topic, store-policy and price requests declined | 28 of 28 | 28 | ≥ 0.95, in CI |
| Tool choice: right tool / exact arguments | 0.989 / 0.966 | 87 | ≥ 0.90, in CI (60-row smoke) |
| Whole conversations passing all 3 runs | 42 of 42 (20/20 rubric) | 42 × 3 | none |
| Answer correctness | 0.890 | 91 | ≥ 0.80, local |
| Answer faithfulness | 0.960 | 91 | none |
| Search: relevant results in the top five / nDCG@5 | 0.827 / 0.911 | 37 | none |

- **Judge check:** On 50 verdicts labeled by hand against the previous judge prompt (population-weighted for stratified sampling), the judge agreed on correctness (Cohen's κ ~0.73; 0.911 unweighted) but missed most unsupported claims on faithfulness (κ ~0.16, specificity ~0.11; 0.635 unweighted). The judge prompt has since been tightened (adding a rationale field and stricter quantifier/attribution checks, lifting flagged unsupported claims from 2.0% to 4.8%) and awaits recalibration, so faithfulness stays reported rather than gated.
- **Cost and latency:** A first product question costs about $0.013 and takes about 9 s; a cart or stock action on a product already shown costs $0.002 to $0.006 and takes about 4 s. Most of that cost is the coordinator's stronger model.
- **Search:** Scored on 37 need-based queries that name no brand or model, with all 276 products across the three search modes' top fives graded by hand. Dense search alone scored nDCG@5 0.904 vs. 0.911 for the full pipeline (BM25 fusion and reranking), a gap 37 queries can't confirm. The older synthetic set scores near 1.0, but half its queries contain a word only one product has, so it measures exact lookup.

Every number with its caveats is in [`docs/design.md`](docs/design.md#measured-results), and the open gaps are [listed there too](docs/design.md#known-shortfalls-and-open-gaps).

## Problems that measuring caught

Four problems that showed up only once they were measured, and what each led to.

1. **The agent said "the listing doesn't specify" for specs the listing gave.** Search results showed only the first 200 characters of a listing. Adding a tool to read full listings (`get_product_details`) took correctness on fact questions from 0.250 to 0.964.
2. **Reranking made up ~80% of a product question's cost initially, and one unanswerable query looped through 12 searches** (\$0.033, 17.5 s). Switching to a faster reranker and capping searches at 3 per task cut that query to \$0.0069 and 9.6 s.
3. **A fresh routing benchmark scored 0.450 where the tuned set scored 0.977.** It exposed store-policy questions (fixed by a prompt rule) and price haggling, which no wording fixed on the small model—it read the rule and delegated anyway. Moving the coordinator to the stronger model made it follow the rule every time, and that benchmark was retired instead of being re-quoted as a held-out score.
4. **First-step evals missed bugs that whole conversations caught.** Stock checks used to live on a separate `inventory` agent that could not search, so checking stock for a product not yet shown failed (0.881 on the conversation suite). Fixing the routing—and later folding `inventory` into `qna` (reads) and `cart` (reservations)—removed that handoff altogether and took conversations to 42/42.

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

The stack runs offline by default with a fake model. For live agents, copy [`.env.example`](.env.example) to `.env` (which already sets `LLM__FAKE=false`), add the three API keys, and ingest the real catalog as described in [`docs/design.md`](docs/design.md#catalog-evaluations-and-deployment). In live mode, try *"Compare wireless earbuds under $100"* followed by *"Add 2 of the first one to my cart"* to exercise hybrid search, follow-up ASIN context, and the approval gate.

## Docs

- [`docs/design.md`](docs/design.md): architecture, agent graph, retrieval pipeline, safety, all results, tradeoffs
- [`docs/decisions.md`](docs/decisions.md): each decision and why
- [`docs/perf.md`](docs/perf.md): cost and latency per turn
- [`docs/ops.md`](docs/ops.md): AWS setup, deploy and teardown
- [`docs/backlog.md`](docs/backlog.md): planned work
