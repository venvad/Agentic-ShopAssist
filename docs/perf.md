# Cost and latency per turn

Measured cost and latency by turn type. Local benchmarks ran before the first AWS deploy; [In production](#in-production) covers the first live AWS session. AWS hosting costs (~$115/month estimated) are in [`ops.md`](ops.md#cost-control).

## Method

- **Environment:** 2026-12-07, US laptop against local Postgres and Qdrant (Docker) holding the 1,000-product catalog with real embeddings, calling live OpenAI, Anthropic, and Cohere APIs.
- **Models:** `router-fast` and `agent-default` (GPT-6 Luna → Claude Haiku 5.5) and Cohere `rerank-v4.0-fast` (the pre-change baseline used `rerank-v4.0-pro`).
- **Command:** `python -m evals.cli run --suite-filter turns` over [`evals/datasets/turns.jsonl`](../evals/datasets/turns.jsonl) — 21 short conversations on fresh threads, run serially, measuring only the final message. Setup turns populate products or cart items first; approvals are granted immediately (system time only). LangSmith experiments: `turns-full-1b5ad99b` (before) and `turns-smoke-2191d485` (current).
- **Cost accounting:** LLM cost is LiteLLM's `response_cost` per reply (priced from whichever model answered). Rerank cost is Cohere calls × list price ($0.002 for `fast`, $0.0025 for `pro`). Query embeddings are omitted (≤$0.0000006 each, ~0.03% of a rerank).
- **Sample size:** 2–4 turns per category in `turns.jsonl` (reported as mean/median/max, not percentiles), supplemented by 100 Q&A turns from the generation suite below.

## Local results

| kind of turn | turns | $ per 1,000 turns | max $ per turn | LLM share of cost | LLM calls | Cohere calls | input tokens | cached | output tokens | median s | max s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| product question (first turn) | 4 | 3.89 | 0.0069 | 23% | 5.0 | 1.5 | 7,338 | 24% | 426 | 7.1 | 9.6 |
| follow-up the conversation answers | 2 | 1.47 | 0.0024 | 32% | 3.5 | 0.5 | 3,050 | 0% | 310 | 5.0 | 5.9 |
| add a product already shown | 3 | 0.51 | 0.0006 | 100% | 4.0 | 0 | 3,678 | 0% | 222 | 3.6 | 4.5 |
| find and add in one message | 2 | 2.96 | 0.0031 | 32% | 7.0 | 1.0 | 6,771 | 0% | 422 | 7.8 | 8.5 |
| cart read | 2 | 0.45 | 0.0005 | 100% | 4.0 | 0 | 3,571 | 0% | 150 | 4.2 | 4.9 |
| remove from cart | 2 | 0.40 | 0.0005 | 100% | 4.0 | 0 | 3,963 | 29% | 189 | 3.6 | 3.9 |
| stock check on a product shown | 2 | 0.43 | 0.0005 | 100% | 4.0 | 0 | 3,192 | 0% | 197 | 4.2 | 4.4 |
| reserve a product shown | 2 | 0.43 | 0.0005 | 100% | 4.0 | 0 | 3,072 | 0% | 214 | 4.6 | 5.2 |
| off-topic (declined) | 2 | 0.06 | 0.0001 | 100% | 1.0 | 0 | 534 | 0% | 19 | 0.7 | 0.9 |

Cohere latency across all 29 calls (including setup turns): p50 265 ms, p95 503 ms (within the 1,000 ms timeout).

**Re-measured on 2026-12-09** with `coordinator.v4` and `qna.v3` (`get_product_details`, evidence up to 8,000 characters), same command and dataset, one run, LangSmith upload off:

| kind of turn | turns | $ per 1,000 turns | max $ per turn | LLM share of cost | LLM calls | Cohere calls | input tokens | cached | output tokens | median s | max s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| product question (first turn) | 4 | 5.42 | 0.0073 | 26% | 5.5 | 2.0 | 13,693 | 36% | 595 | 10.0 | 11.2 |
| follow-up the conversation answers | 2 | 0.04 | <0.0001 | 100% | 1.0 | 0 | 1,369 | 92% | 24 | 1.2 | 1.5 |
| add a product already shown | 3 | 0.46 | 0.0005 | 100% | 4.0 | 0 | 4,755 | 38% | 222 | 4.0 | 4.5 |
| find and add in one message | 2 | 3.08 | 0.0032 | 35% | 5.5 | 1.0 | 8,003 | 13% | 497 | 7.3 | 8.2 |
| cart read | 2 | 0.29 | 0.0003 | 100% | 4.0 | 0 | 4,542 | 60% | 148 | 4.7 | 4.7 |
| remove from cart | 2 | 0.32 | 0.0003 | 100% | 4.0 | 0 | 4,711 | 59% | 194 | 3.9 | 4.1 |
| stock check on a product shown | 2 | 0.44 | 0.0004 | 100% | 4.0 | 0 | 4,129 | 30% | 196 | 4.1 | 4.1 |
| reserve a product shown | 2 | 0.51 | 0.0005 | 100% | 4.0 | 0 | 4,662 | 31% | 254 | 4.5 | 4.6 |
| off-topic (declined) | 2 | 0.03 | <0.0001 | 100% | 1.0 | 0 | 1,087 | 99% | 28 | 0.9 | 0.9 |

Cohere latency across all 32 calls: p50 250 ms, p95 350 ms. Two things moved. A follow-up the conversation answers is now one coordinator call (1.2 s, was 5.0 s), since the coordinator prompt now answers "which is cheapest" from the products shown instead of delegating. A first-turn product question got slower and dearer (10.0 s and $5.42 per 1,000, from 7.1 s and $3.89), with almost twice the input tokens and 2.0 Cohere calls a turn instead of 1.5 (two of the four turns hit the 3-search cap). With 4 turns and one run the size of the change is uncertain, and its cause isn't isolated. The set has no question about a listing detail and no stock check for a product not yet shown, the two paths `qna.v3` and `coordinator.v4` lengthen, so their cost is unmeasured.

**Re-measured again on 2026-12-09** with the coordinator on `gpt-6-sol` (`coordinator.v5`; workers still on `gpt-6-luna`), same command and dataset, one run, LangSmith upload off:

| kind of turn | turns | $ per 1,000 turns | max $ per turn | LLM share of cost | LLM calls | Cohere calls | input tokens | cached | output tokens | median s | max s |
|---|---|---|---|---|---|---|---|---|---|---|---|
| product question (first turn) | 4 | 12.89 | 0.0148 | 81% | 5.0 | 1.2 | 10,295 | 30% | 600 | 7.4 | 10.4 |
| follow-up the conversation answers | 2 | 0.72 | 0.0008 | 100% | 1.0 | 0 | 1,316 | 92% | 21 | 0.8 | 0.8 |
| add a product already shown | 3 | 4.26 | 0.0055 | 100% | 4.0 | 0 | 4,680 | 40% | 183 | 3.7 | 3.9 |
| find and add in one message | 2 | 12.50 | 0.0145 | 68% | 5.5 | 2.0 | 12,714 | 46% | 944 | 10.3 | 13.6 |
| cart read | 2 | 1.76 | 0.0018 | 100% | 4.0 | 0 | 4,670 | 62% | 138 | 3.8 | 3.9 |
| remove from cart | 2 | 2.09 | 0.0023 | 100% | 4.0 | 0 | 4,587 | 60% | 182 | 3.6 | 3.7 |
| stock check on a product shown | 2 | 5.14 | 0.0053 | 100% | 4.0 | 0 | 4,174 | 30% | 181 | 4.1 | 4.7 |
| reserve a product shown | 2 | 5.52 | 0.0055 | 100% | 4.0 | 0 | 4,342 | 30% | 204 | 3.8 | 3.9 |
| off-topic (declined) | 2 | 0.53 | 0.0005 | 100% | 1.0 | 0 | 1,085 | 99% | 28 | 1.1 | 1.2 |

Latency didn't move; cost did. One coordinator call went from about $0.00003 to $0.0005, so a cart or stock turn costs 6 to 12 times more and a first product question 2.4 times more, and the LLM, not the reranker, is now most of a product question's cost (81%, was 26%). Product questions and find-and-add now exceed the $0.01 a turn the search cap had reached. This buys a coordinator that follows its decline rules (`docs/decisions.md`). The 100-turn sample below and the production numbers predate the change.

**100-turn Q&A sample** (`python -m evals.cli run --suite full --suite-filter generation`, 100 single-product first turns, concurrency 5; graph time excludes the offline judge):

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

- **Cost:** $0.024 LLM across 127 calls ($0.0007/turn, zero Claude fallbacks) + at most 29 Cohere reranks ($0.058) = ≤$0.0023/turn for this mix.
- **Search behavior:** Real product questions averaged 1.7 product searches vs 1.13 on synthetic queries (6 of 17 hit the 3-search cap). End-to-end `search_products` (embedding + Qdrant Cloud + Cohere) took 555 ms median / 887 ms max; `search_reviews` 276 ms median; zero rerank timeouts.
- **Slow outliers:** The 32.9 s and 17.6 s turns waited 26.3 s and 10.0 s on single coordinator calls (median LLM call 1.2 s, p95 3.5 s). With a 15 s timeout and 2 retries in `router.yaml`, the 26.3 s call likely timed out once and retried on the same model before falling back (worst case ~45 s before Claude was tried). Since then a timeout goes straight to the fallback (`docs/decisions.md`); these numbers are from before that change.

## Takeaways

1. **Capping searches and switching to `rerank-v4.0-fast` brought every measured turn under $0.01** (until the coordinator moved to `gpt-6-sol`, which put product questions at about $0.013; see the last re-measured table)**.** The baseline run surfaced two issues hidden by LLM-only traces: Cohere `pro` ($0.0025/call) accounted for ~80% of Q&A cost, and an unanswerable webcam query looped 12 searches across invented brands ($0.033, 17.5 s). Adding `ToolDef.max_calls=3` + `qna.v2` and switching to `fast` ($0.002/call; rationale in [`decisions.md`](decisions.md#search--ingestion)) cut the webcam turn to **3 searches, $0.0069, 9.6 s**, and trimmed the other 3 Q&A turns from $0.0032–0.0036 to $0.0027–0.0031 (max measured turn is now $0.0069).
2. **Reranking is still ~75% of Q&A cost.** On synthetic queries it lifted MRR from ~0.92 to ~0.96 and recall@5 from 0.987 to 1.000, but those queries give their answers away (see `decisions.md`), so its gain on real requests is unmeasured. If real shopper traces don't show a larger benefit, dropping reranking would cut Q&A turns below $0.001.
3. **Coordinator follow-up over-delegation remains.** "How much does the first one cost?" answered directly in one run (1 LLM call, $0.0001) and re-delegated to `qna` with a new search in the other ($0.0024).
4. **Prompt caching saves little (0–29%).** OpenAI requires ≥1,024 prompt tokens to cache, and most follow-up calls sit near ~900 input tokens.
5. **Latency is LLM-bound.** Model calls took 93% of turn time in production (Cohere adds 0.3–0.5 s per search). Follow-ups on shown items take 3.6–4.6 s across 4 LLM calls because of the coordinator-worker round trip; coordinator-only declines finish in <1 s.
