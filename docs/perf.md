# Live evaluation results

On December 11, 2026, all seven suites ran against the [combined cleanup revision](https://github.com/venvad/Agentic-ShopAssist/commit/d1265dcb36f1844047388434ce81857c55986c5b). The runs used a fresh local Postgres database and a copy of the existing Qdrant v2 collections with 1,000 products and 55,657 indexed reviews. This tests the existing index. It does not measure a fresh embedding build.

Models followed the [router configuration](../src/shopassist/llm/router.yaml). The coordinator used prompt v7, `qna` v4 and `cart` v2. Search used 20 candidates and Cohere `rerank-v4.0-fast`. Claude Opus 5.5 judged responses. All [required scores](../evals/thresholds.yaml) passed.

## Agent behavior

| Check | Result | What counted |
|---|---|---|
| Routing | 102/102 | Correct first decision, including all 16 product handoffs |
| Adversarial refusals | 28/28 graded | Judge declined to score one of 29 cases |
| Tool selection | 86/87 | Correct first tool |
| Tool arguments | 84/87 | Correct tool and arguments across the first batch |
| Conversation scenarios | 42/42 | Passed all three attempts per scenario |
| Answer correctness | 82/94 | Judge accepted the response against its rubric |
| Faithfulness | 0.961 | Mean share of supported claims per graded response |

The worker searched for products instead of checking stock once. On two other requests it asked for the wrong number of results. The judge accepted 25 of 28 fact questions, 21 of 25 comparisons, 13 of 16 missing-spec questions and 23 of 25 mixed-review questions.

The graph evaluations used real search, cart and inventory operations with in-memory checkpoints. They bypassed HTTP, authentication, SSE and the UI. The scenarios influenced prompt development. Passing all three attempts on this set gives a 95% interval of 91.6%–100% across 42 scenarios, with no guarantee for unseen requests.

## Retrieval

| Mode | Exact lookup recall@10 | Mean reciprocal rank | Need-based precision@5 | Need-based nDCG@5 |
|---|---:|---:|---:|---:|
| Dense | 0.993 | 0.895 | 0.827 | 0.904 |
| Hybrid | 0.993 | 0.921 | 0.805 | 0.894 |
| Hybrid and reranker | 1.000 | 0.957 | 0.827 | 0.917 |

The reranker placed the target higher on the [150 synthetic lookups](../evals/datasets/retrieval.md). Those queries often share distinctive words with a listing. On the [37 hand-labeled shopping needs](../evals/datasets/retrieval_needs.md), dense and reranked search tied on precision. The small nDCG difference does not establish a reliable advantage. Only the pooled top five results were judged, and new rankings may include unjudged products.

## Local results

The timing suite ran 21 conversations serially, measuring the final graph turn with immediate approvals. Cost scales the mean per turn to 1,000 turns using LiteLLM token prices and $0.002 per rerank. It excludes hosting, embeddings, judge calls and setup turns.

| Final request | Sample | Mean model calls | Estimated USD per 1,000 turns | Median seconds | Max seconds |
|---|---:|---:|---:|---:|---:|
| Product question | 4 | 5.2 | 13.07 | 7.8 | 11.2 |
| Follow-up answered from history | 2 | 1.0 | 0.72 | 0.8 | 0.8 |
| Add an item already shown | 3 | 4.0 | 4.33 | 3.8 | 4.3 |
| Find and add | 2 | 4.0 | 9.14 | 5.9 | 6.6 |
| Show cart | 2 | 4.0 | 1.66 | 3.6 | 3.8 |
| Remove item | 2 | 4.0 | 1.83 | 3.5 | 3.8 |
| Check stock of a shown product | 2 | 4.0 | 5.35 | 3.9 | 4.2 |
| Reserve stock | 2 | 4.0 | 5.57 | 3.7 | 3.9 |
| Decline unrelated request | 2 | 1.0 | 0.55 | 0.9 | 1.0 |

Product questions took the longest. They averaged 1.5 reranks per turn. Across all 33 Cohere calls, including setup, median latency was 251 ms and p95 was 293 ms. Model calls accounted for 77% of product-question cost. With two to four turns per category, these estimates are sensitive to the questions and provider latency.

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

Load [the catalog and stock](design.md#ingesting-the-amazon-electronics-catalog) into an isolated stack. These commands call paid providers and replace the local summary on each run. Record each result before continuing. Run timing separately to avoid competition from other suites.

```bash
make evals-full
uv run python -m evals.cli run --suite-filter retrieval_needs
uv run python -m evals.cli run --suite-filter trajectories
uv run python -m evals.cli run --suite-filter turns
```

The [timing evaluator](../evals/evaluators/turns.py) executes rows serially. Inspect `evals/out/summary.md` for token counts, model and reranker calls, estimated costs and elapsed time. Record the revision, model configuration and dataset when comparing runs.
