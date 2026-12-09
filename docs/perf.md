# Cost and latency per turn

What one turn costs and how long it takes, by kind of turn. Every number below was measured; how is described first. Most were measured locally, before the first deploy; [In production](#in-production) has the first numbers from AWS. AWS hosting costs are separate, estimated in [`ops.md`](ops.md); the first full day of billing wasn't available yet when this was written.

## How it was measured

- **When and where:** 2026-12-07, from a laptop in the US, against the local Postgres and Qdrant (Docker) holding the 1,000-product catalog with real embeddings. The index also holds the 30 synthetic test products, with fake embeddings, as it did for the M7 evals.
- **Models:** Tier 1 (`router-fast` and `agent-default`: GPT-6 Luna, with Claude Haiku 5.5 as fallback) and Cohere `rerank-v4.0-fast`. The first run, before the changes below, used `rerank-v4.0-pro`.
- **Command:** `python -m evals.cli run --suite-filter turns`, over [`evals/datasets/turns.jsonl`](../evals/datasets/turns.jsonl): 21 short conversations on new threads, of which only the last message is measured. Setup messages put products in the conversation, or items in the cart, first. Approvals are granted at once, so an approved turn includes its resume. Turns ran one at a time. LangSmith experiments `turns-full-1b5ad99b` (before) and `turns-smoke-2191d485` (after).
- **Cost:** LLM cost is LiteLLM's own figure for each reply, priced from the model that answered. Rerank cost is the calls that reached Cohere × Cohere's list price in LiteLLM's price table ($0.002 for `fast`, $0.0025 for `pro`). Query embeddings are left out: at most about $0.0000006 each, 0.03% of a rerank.
- **Small samples:** 2–4 turns per kind, so these are means, medians and maxima, not percentiles. Q&A also has a sample of 100 turns from the generation suite's traces, below.

## Results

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

Cohere latency over all 29 calls, setup turns included: p50 265 ms, p95 503 ms, inside the 1,000 ms timeout.

**Q&A over 100 turns**, from the generation suite's traces (`python -m evals.cli run --suite full --suite-filter generation`: 100 synthetic questions about one product each, as first turns, rows run five at a time). LLM cost is summed from each reply; Cohere calls are the `search_products` runs that returned products; time is the graph's own run, without the judge's check that follows it.

| run | reranker, search cap | LLM $ per turn | Cohere calls per turn | $ per turn: mean | median | p95 | max | graph time: median | p95 |
|---|---|---|---|---|---|---|---|---|---|
| M7 (`generation-full-e2e87a95`) | `pro`, none | 0.00074 | 1.27 (max 5) | 0.0039 | 0.0032 | 0.0084 | 0.0137 | 6.0 s | 10.0 s |
| now (`generation-full-ae7a7a17`) | `fast`, 3 searches | 0.00069 | 1.13 (max 3) | 0.0030 | 0.0027 | 0.0049 | 0.0068 | 6.7 s | 10.0 s |

The same run kept the answers' quality: the right product was shown for 0.970 of the questions (0.950 in M7) and faithfulness was 0.942 (0.929). Each turn here is a first-turn question on a new thread; the `turns` run above, one turn at a time, measured a median of 7.1 s for the same kind of turn.

## In production

The first turns on AWS (ECS Fargate in `us-east-1`, RDS Postgres, Qdrant Cloud), on 2026-12-08: one manual session of 34 turns through the UI, plus the deploy workflow's smoke-test turn after each of two deploys. Time is the server's `turn.duration_ms` metric, from the request to the turn's end, so the network to the shopper isn't in it; the CloudWatch metric and the LangSmith traces agree turn by turn. The mix of turns is whatever one person tried, so these are a first look, not a benchmark.

| kind of turn | turns | median s | max s |
|---|---|---|---|
| answered by the coordinator alone (greetings, declines, follow-ups from the conversation) | 7 | 1.3 | 2.7 |
| cart and inventory (read, add, remove, check stock, reserve) | 12 | 3.1 | 6.6 |
| product questions (qna) | 17 | 8.1 | 32.9 |
| **all** | **36** | **6.1** (p95 17.6) | **32.9** |

- **LLM cost:** $0.024 over 127 calls, $0.0007 a turn, as measured locally. Every call was answered by GPT-6 Luna: no fallbacks.
- **Cohere:** 29 product searches, so at most 29 reranks ($0.058; a search that finds nothing isn't reranked). All told, at most $0.0023 a turn for this mix.
- **Real questions searched more.** The 17 product questions made 1.7 product searches each, against 1.13 for the 100 synthetic ones, and 6 of them stopped at the 3-search cap.
- **Search is fast from AWS:** `search_products` (query embedding, hybrid search in Qdrant Cloud and the Cohere rerank) took 555 ms at the median and 887 ms at most; `search_reviews` 276 ms. No search fell back to the unreranked order.
- **Latency is LLM time:** 93% of the turns' time was spent in model calls. A model call took 1.2 s at the median and 3.5 s at p95.
- **The slow turns are slow model calls.** The 32.9 s turn spent 26.3 s in one coordinator call (1,148 tokens in, 280 out), the 17.6 s turn 10.0 s in another. The coordinator's timeout is 15 s, so the 26.3 s call most likely timed out once and was retried on the same model; the trace shows one span, so this can't be confirmed. `router.yaml` retries a timed-out call twice before falling back to Claude, so a coordinator call can take up to about 45 s before the fallback is tried.

## What the first run found, and what changed

The first `turns` run, with `rerank-v4.0-pro` and no limit on searches, found three things:

1. **Cohere reranking was about 80% of a Q&A turn's cost:** $0.0025 a search against about $0.0007 for all of the turn's LLM calls. The spec's budget (§9) and the M7 cost figure ($0.00074) both left it out, because the app calls Cohere directly and no trace carries its cost.
2. **A question the catalog can't answer looped.** "A webcam for video calls under $50" found no webcam under $50, so the qna worker searched 12 times in 4 steps, several times for brands the shopper never named (Logitech C270, NexiGo N60, AUSDOM): $0.033 and 17.5 s for one turn. Nothing bounded it: the `search_products` description asked for up to 5 parallel queries, qna may take 5 steps, and nothing stopped a worker from searching again.
3. **`rerank-v4.0-fast` was the better buy:** M2 had measured the same quality as `pro` and kept `pro` on latency alone, before its cost had been measured.

Two changes followed (reasons in [`decisions.md`](decisions.md#m9)): qna may search products at most 3 times per task, with a prompt rule against searching for brands the task doesn't name (`qna.v2`), and the reranker is now `fast`. The effect on the same turns:

| | before | after |
|---|---|---|
| the webcam question | 12 Cohere calls, $0.033, 17.5 s | 3 Cohere calls, $0.0069, 9.6 s |
| the other three product questions | $0.0032–0.0036 | $0.0027–0.0031 |
| Q&A, the 100 generation questions | $0.0039 mean, $0.0137 max | $0.0030 mean, $0.0068 max |

## Findings

1. **Every kind of turn is under the $0.01 target.** The 3-search cap bounds a Q&A turn's reranking at $0.006, and the most expensive turn measured now costs $0.0069. Before it, one of M7's 100 answerable questions cost $0.0137 (5 searches), and the webcam question $0.033.
2. **Turns that act on products already in the conversation are cheap:** adding, removing, reserving, checking stock or reading the cart costs $0.0003–0.0006 and takes 3.5–5 s: four LLM calls and no search, because the coordinator passes the product IDs it already has.
3. **Reranking is still most of a Q&A turn's cost** (about 75%). On M2's synthetic queries it lifted MRR from about 0.92 to 0.96 and recall@5 from 0.987 to 1.000, but those queries give their answers away (see `decisions.md`), so its gain on real requests is unmeasured. If real shopper queries traced from the UI don't show a larger gain, dropping it would cut a Q&A turn to under $0.001.
4. **The coordinator sometimes re-checks what the conversation already says.** "How much does the first one cost?" was answered directly in one run (1 LLM call, $0.0001) and sent back to qna, with a new search, in the other ($0.0024). It is the routing miss M4 and M7 recorded on `answer` rows.
5. **Prompt caching saves little.** 0–29% of input tokens were cached. OpenAI caches only prompts of at least 1,024 tokens, and most calls here are shorter (about 900 input tokens a call for the follow-up kinds).
6. **Latency is LLM time.** A Q&A turn takes about 7 s at the median and 10 s at p95; a follow-up 3.5–5 s; a declined off-topic message under a second, since the coordinator answers it alone. Cohere adds 0.3–0.5 s per search. In production, model calls were 93% of the turns' time.
