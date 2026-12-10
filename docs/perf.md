# Cost and latency per turn

Measured cost and latency by turn type. [In production](#in-production) covers the first live AWS session. AWS hosting costs (~$115/month estimated) are in [`ops.md`](ops.md#cost-control).

## Method

- **Environment:** 2026-12-09, US laptop against local Postgres and Qdrant (Docker) holding the 1,000-product catalog with real embeddings, calling live OpenAI, Anthropic, and Cohere APIs.
- **Agents:** two workers: `qna` (with `check_availability`) and `cart` (with `reserve_items`). The 100-turn sample and the production session below were measured with a third `inventory` worker holding those two tools.
- **Models:** coordinator on `gpt-6-sol` (low reasoning, `coordinator.v6`), workers on `gpt-6-luna` (`qna.v4`, `cart.v2`), both falling back to Claude Haiku 5.5 when measured (the coordinator's fallback is now Claude Sonnet 5.5); Cohere `rerank-v4.0-fast`.
- **Command:** `python -m evals.cli run --suite-filter turns` over [`evals/datasets/turns.jsonl`](../evals/datasets/turns.jsonl): 21 short conversations on fresh threads, run serially, one run, measuring only the final message. Setup turns populate products or cart items first; approvals are granted immediately (system time only).
- **Cost accounting:** LLM cost is LiteLLM's `response_cost` per reply (priced from whichever model answered). Rerank cost is Cohere calls × list price ($0.002). Query embeddings are omitted (≤$0.0000006 each).
- **Sample size:** 2–4 turns per category (reported as mean/median/max, not percentiles), supplemented by 100 Q&A turns from the generation suite below.
- **Not measured:** no turn asks about a listing detail or checks stock for a product not yet shown, the two paths with an extra step.

## Local results

| kind of turn | turns | $ per 1,000 turns | max $ per turn | LLM share of cost | LLM calls | Cohere calls | input tokens | cached | output tokens | median s | max s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| product question (first turn) | 4 | 13.21 | 0.0156 | 77% | 5.0 | 1.5 | 10,624 | 50% | 726 | 9.1 | 10.6 |
| follow-up the conversation answers | 2 | 0.70 | 0.0007 | 100% | 1.0 | 0 | 1,349 | 92% | 20 | 1.0 | 1.0 |
| add a product already shown | 3 | 4.31 | 0.0056 | 100% | 4.0 | 0 | 5,271 | 49% | 192 | 3.8 | 4.3 |
| find and add in one message | 2 | 10.72 | 0.0110 | 72% | 5.0 | 1.5 | 10,167 | 60% | 906 | 10.2 | 12.3 |
| cart read | 2 | 1.84 | 0.0019 | 100% | 4.0 | 0 | 5,154 | 55% | 144 | 3.6 | 3.7 |
| remove from cart | 2 | 2.10 | 0.0023 | 100% | 4.0 | 0 | 5,212 | 74% | 179 | 4.5 | 5.1 |
| stock check on a product shown | 2 | 5.10 | 0.0052 | 100% | 4.0 | 0 | 5,208 | 67% | 174 | 4.1 | 4.2 |
| reserve a product shown | 2 | 5.52 | 0.0056 | 100% | 4.0 | 0 | 5,129 | 46% | 192 | 3.7 | 4.0 |
| off-topic (declined) | 2 | 0.53 | 0.0005 | 100% | 1.0 | 0 | 1,121 | 99% | 27 | 0.9 | 0.9 |

Cohere latency across all 29 calls (including setup turns): p50 259 ms, p95 404 ms (within the 1,000 ms timeout).

Folding the inventory worker into qna and cart left cost and LLM calls where they were: a stock check or reservation on a shown product is still 4 calls. First product questions took 9.1 s (9.3 s in a second run) against 7.4 s in the earlier three-worker measurement, but the three-worker code run again the same evening took 8.9 s, so the difference is the providers' speed that day, not the change.

Three changes shaped these numbers:

- **Cheaper reranker and a search cap.** The first run used `rerank-v4.0-pro` ($0.0025/call, about 80% of a product question's cost), and an unanswerable query ("a webcam under $50") looped through 12 searches ($0.033, 17.5 s). `rerank-v4.0-fast` and `ToolDef.max_calls=3` on `search_products` cut that query to $0.0069 and 9.6 s.
- **Follow-ups answered from the conversation.** "Which of those is the cheapest?" is one coordinator call (0.8 s) instead of a delegation and a new search (5.0 s).
- **The coordinator on `gpt-6-sol`.** One coordinator call went from about $0.00003 to $0.0005, so a cart or stock turn costs 6 to 12 times more (was $0.0003–0.0005) and a first product question 2.4 times more (was $0.0054). Latency didn't move. This buys a coordinator that follows its decline rules ([`decisions.md`](decisions.md#agents--guardrails)).

**100-turn Q&A sample**, measured before the coordinator moved to `gpt-6-sol` (`python -m evals.cli run --suite full --suite-filter generation`, 100 single-product first turns, concurrency 5; graph time excludes the offline judge):

| run | reranker, search cap | LLM $ / turn | Cohere calls / turn | $ / turn: mean | median | p95 | max | graph time: median | p95 |
|---|---|---|---|---|---|---|---|---|---|
| before (`generation-full-e2e87a95`) | `pro`, none | 0.00074 | 1.27 (max 5) | 0.0039 | 0.0032 | 0.0084 | 0.0137 | 6.0 s | 10.0 s |
| current (`generation-full-ae7a7a17`) | `fast`, max 3 | 0.00069 | 1.13 (max 3) | 0.0030 | 0.0027 | 0.0049 | 0.0068 | 6.7 s | 10.0 s |

Quality held steady across the change: right product shown 0.970 (was 0.950) and faithfulness 0.942 (was 0.929).

## In production

First 36 turns on AWS (ECS Fargate `us-east-1`, RDS Postgres, Qdrant Cloud, 2026-12-08): one 34-turn manual UI session plus two deploy smoke-test turns. Server-side `turn.duration_ms` (excludes client network); CloudWatch metrics and LangSmith traces agree turn by turn.

| kind of turn | turns | median s | max s |
|---|---|---|---|
| coordinator alone (greetings, declines, history follow-ups) | 7 | 1.3 | 2.7 |
| cart and inventory | 12 | 3.1 | 6.6 |
| product questions (qna) | 17 | 8.1 | 32.9 |
| **all** | **36** | **6.1** (p95 17.6) | **32.9** |

- **Cost:** $0.024 LLM across 127 calls ($0.0007/turn, zero Claude fallbacks; the coordinator was still on `gpt-6-luna`) + at most 29 Cohere reranks ($0.058) = ≤$0.0023/turn for this mix.
- **Search behavior:** Real product questions averaged 1.7 product searches vs 1.13 on synthetic queries (6 of 17 hit the 3-search cap). End-to-end `search_products` (embedding + Qdrant Cloud + Cohere) took 555 ms median / 887 ms max; `search_reviews` 276 ms median; zero rerank timeouts.
- **Slow outliers:** The 32.9 s and 17.6 s turns waited 26.3 s and 10.0 s on single coordinator calls (median LLM call 1.2 s, p95 3.5 s). With a 15 s timeout and 2 retries in `router.yaml`, the 26.3 s call likely timed out once and retried on the same model before falling back (worst case ~45 s before Claude was tried). Since then a timeout goes straight to the fallback (`docs/decisions.md`); these numbers are from before that change.

## Takeaways

1. **The coordinator's model is now most of the cost.** The LLM is 77% of a product question's cost and all of a cart or stock turn's. Product questions cost about $0.013 and find-and-add about $0.011, above the $0.01 the search cap had reached.
2. **Reranking is about a quarter of a product question's cost** ($0.002 a search, 1.5 searches a turn). It lifts exact lookups (MRR ~0.92 to ~0.96 on the synthetic set), but the hand-labelled need-based set can't show that it helps there (see [`decisions.md`](decisions.md#evals--observability)).
3. **Prompt caching covers 45–75% of input tokens on multi-call turns** and over 90% on turns the coordinator answers alone.
4. **Latency is LLM-bound.** Model calls took 93% of turn time in production (Cohere adds 0.3–0.5 s per search). Follow-ups on shown items take 3.6–4.5 s across 4 LLM calls because of the coordinator-worker round trip; coordinator-only replies finish in about 1 s.
