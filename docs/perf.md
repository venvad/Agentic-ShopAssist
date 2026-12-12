# Cost and latency

These historical measurements describe different revisions. Use the [turn suite](../evals/datasets/turns.md) to measure the current graph. For infrastructure costs and shutdown instructions, see [operations](ops.md#cost-control).

## Local results

On December 9, 2026, a US laptop ran 21 scripted conversations against local Postgres and Qdrant with 1,000 products. Calls went to live providers. The coordinator used GPT-6 Sol with prompt v6. Both workers used GPT-6 Luna. The coordinator’s fallback has since changed.

Only the final turn of each conversation was timed. Approval was immediate. Dollar figures combine LiteLLM’s reported model cost and $0.002 per Cohere rerank. They exclude embeddings and hosting. The per-thousand figure scales the sample mean. With two to four observations per category, treat these as examples.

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

A follow-up answered from history took one model call. A product search averaged five calls and 1.5 reranks. The model calls accounted for most of the cost. The largest latency difference was between requests that could reuse conversation context and those that required a fresh search.

## In production

On December 8, 2026, CloudWatch recorded one 34-turn UI session and two smoke tests in AWS us-east-1. The deployed version still had a separate inventory worker and used GPT-6 Luna for coordination. These are server times for that session.

| kind of turn | turns | median s | max s |
|---|---|---|---|
| coordinator alone (greetings, declines, history follow-ups) | 7 | 1.3 | 2.7 |
| cart and inventory | 12 | 3.1 | 6.6 |
| product questions (qna) | 17 | 8.1 | 32.9 |
| **all** | **36** | **6.1** (p95 17.6) | **32.9** |

The slowest turn spent 26.3 seconds on one coordinator call. The router now switches providers immediately on timeout. This small sample cannot establish typical production latency or the impact of that change.

## Reproduce

Use a dedicated evaluation database with the catalog and warehouse stock loaded. Run the timing suite without other evaluations competing for the same resources.

```bash
uv run python -m evals.cli run --suite-filter turns
```

The [evaluator](../evals/evaluators/turns.py) executes rows serially. Inspect `evals/out/summary.md` for token counts, model and reranker calls, estimated costs and elapsed time. Record the revision, model configuration and dataset when comparing runs.
