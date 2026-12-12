# ShopAssist

A **Python and FastAPI backend for a shopping assistant** that searches 1,000 electronics products and 55,657 reviews, updates carts and reserves stock across three simulated warehouses.

What happens if a connection drops after a shopper approves a cart addition? **LangGraph checkpoints** preserve the proposed action. PostgreSQL records an **idempotency key** in the same transaction as the cart update. Replaying that operation cannot double the quantity.

[Architecture](docs/design.md) · [Decisions](docs/decisions.md) · [Live evaluations](docs/perf.md) · [AWS runbook](docs/ops.md)

## From a question to a stock reservation

> “Which earbuds under $80 have good battery life? Hold two pairs of the cheaper ones.”

```mermaid
flowchart LR
    Client[Streamlit] -->|JWT and SSE| API[FastAPI]
    API --> C[LangGraph coordinator]
    C --> Q["Product Q&A"]
    C --> A[Cart and reservations]
    Q --> Search[Qdrant and Cohere]
    Q --> P[(PostgreSQL)]
    A -->|Cart and stock transactions| P
    C -->|Checkpoints| P
```

1. **Find evidence.** The coordinator delegates one task at a time to two specialists. The Q&A worker searches dense embeddings and BM25 in Qdrant, applying the budget to both searches before reciprocal rank fusion. Cohere reranks the candidates. Review excerpts stay attached to the product IDs the worker actually retrieved.
2. **Confirm intent.** If the product is ambiguous, the assistant asks the shopper to choose. The cart worker proposes a reservation. The server resolves titles and prices, saves a checkpoint and streams an approval request. A price change requires a fresh decision.
3. **Commit once.** PostgreSQL serializes retries by operation key, locks stock rows in a consistent order and allocates all requested units or none. A reservation lasts 30 minutes. Adding to a cart is a separate, approval-gated operation and holds no stock.

## Where to review the implementation

| Failure mode | Implementation and evidence |
|---|---|
| A model reports success before its tool runs | The [worker](src/shopassist/agents/worker.py) discards premature reports. [Graph tests](tests/graph/test_coordinator_graph.py) cover approval, replay and price changes. |
| Two shoppers compete for the last unit | The [inventory repository](src/shopassist/infra/repositories/inventory.py) allocates inside a transaction. [Concurrency tests](tests/integration/test_reservations.py) race 20 requests for five units. |
| A provider stalls or the client disconnects | [Model fallback](src/shopassist/llm/router.yaml), a [60-second request deadline](src/shopassist/agents/runner.py) and a thread lease bound the work. [Stream tests](tests/graph/test_runner.py) exercise cancellation and recovery. |

## What the evaluations showed

December 11, 2026 · Live OpenAI, Anthropic and Cohere APIs · Local PostgreSQL and Qdrant

| Measurement | Result |
|---|---:|
| Correct coordinator decision | 102/102 |
| Correct first tool and arguments | 84/87 |
| Conversation scenarios passing all three attempts | 42/42 |
| Follow-up answers accepted by the rubric judge | 82/94 |
| Median time for a first product question | 7.8 s across 4 turns |

The conversation tests check final carts and reservations in PostgreSQL. These scenarios informed prompt development. Separate [cross-layer tests](tests/api/test_cross_layer.py) exercise authentication, SSE, approval recovery and Streamlit.

**Reranking helped exact lookup.** Mean reciprocal rank rose from 0.921 to 0.957 over 150 synthetic queries. On 37 hand-labeled shopping needs, dense search and the full pipeline tied at 0.827 precision@5. The [full report](docs/perf.md) includes misses, costs, sample sizes and limitations.

## Verify locally

With [uv](https://docs.astral.sh/uv/) and Docker running, the following checks need no API keys.

```bash
uv python install 3.14
uv sync --frozen
make check
```

This runs Ruff, import checks, strict mypy and pytest. Testcontainers starts real PostgreSQL and Qdrant instances. Scripted models exercise tool calls, approvals and retries deterministically.

To explore the UI, run `make dev` without a `.env` file. In another terminal, run `make seed` once. [Open Streamlit](http://localhost:8501) and register with access code `local-access`. Offline chat returns a fixed notice. For real model calls, follow the [live catalog setup](docs/design.md#ingesting-the-amazon-electronics-catalog).

[Terraform](infra/terraform/) provisions ECS Fargate, RDS and an HTTPS load balancer. The [deployment workflow](.github/workflows/deploy.yaml) runs migrations before rollout and checks a live search for a known product. CloudWatch records turn outcomes and latency. Optional LangSmith traces connect model calls to shopper feedback.
