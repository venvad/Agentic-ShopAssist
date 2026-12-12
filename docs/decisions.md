# Architecture decisions

[Design](design.md) walks through a request. This document explains choices that affect correctness, cost or deployment.

## Architecture & API

### One application with separate entry points

FastAPI serves shoppers. Ingestion runs as a batch command. Evaluation builds the same graph and services in a separate process. Keeping these entry points in one Python package lets them share typed domain interfaces and avoids a network hop between each tool and its data.

FastAPI creates provider clients and the database pool in its lifespan. The graph receives a mapping of chat models, so tests can substitute scripted models without importing provider clients or opening connections at import time.

### Postgres owns durable state

Commerce writes need transactions. Threads, rate limits, leases and LangGraph checkpoints also fit Postgres at the current scale. A separate cache would add a second coordination system. The main cost is contention for database connections. Keep provider calls outside database transactions.

A thread lease has both an expiration and an owner ID. An expired request cannot release a newer owner’s lease. Cancellation waits for the graph to finish unwinding because a late checkpoint could otherwise overwrite the next turn. The lease controls concurrent turns on one thread. Inventory still needs row locks across threads and shoppers.

### Stream progress and one final answer

The coordinator may delegate after generating text. Showing that text immediately could expose a premature claim that an action succeeded. The API streams steps, tool summaries and approval requests, then emits the complete answer after the output guard. This delays visible answer text. It also lets the UI display the same answer the graph saves.

The runner reads the final graph update directly. It fetches the cart even on a greeting because the completion event promises a current cart. Streamlit and FastAPI share [Pydantic event models](../src/shopassist/agents/events.py), so the UI image needs only the UI dependency group, settings and schema.

## Search & Ingestion

### Use two retrieval signals

Dense embeddings match paraphrases. BM25 helps with model names and rare terms. Reciprocal rank fusion combines rankings without assuming that the raw scores have the same scale. Filtering both candidate searches by price prevents expensive results from crowding out affordable ones.

Cohere reranks product candidates. The additional API call costs time and money, so a task allows three product searches. If the reranker times out or its service fails, the fused ranking remains usable. The [hand-labeled dataset](../evals/datasets/retrieval_needs.md) is too small to conclude that reranking improves general shopping requests. Revisit this choice with more independently judged queries.

### Separate catalog updates from index promotion

Postgres holds product details, prices and stock. Qdrant holds vectors and filter fields. Comparing actual catalog columns with `IS DISTINCT FROM` catches changes to ratings and other metadata without maintaining a separate hash. Migration 0003 keeps the legacy column readable by older tasks during rollout.

Ingestion creates a fresh pair of Qdrant collections and verifies point counts before marking a build complete. Reusing a failed build could mix old and new vectors. Both search aliases move in one Qdrant operation. The catalog has no matching version switch, so a rebuild rejects changes to the reviewed product set, embedded text or prices. Use a separate stack for a different dataset. [Rebuild instructions](design.md#rebuilding-the-index) cover evaluation and promotion.

## Agents & Guardrails

### Split tools by access

The coordinator handles conversation and determines the next task. The question-answering worker reads public catalog, review and stock data. The cart worker acts on one authenticated shopper’s cart and reservations. Both use [one worker graph](../src/shopassist/agents/worker.py) with different tools and step limits.

This separation makes tool access and failures easier to test. It costs extra model round trips on simple requests. The coordinator checks the turn token budget between delegations, so a worker can take the turn over budget before the next check. Step limits and the request deadline bound execution.

### Preserve the order of tool calls and reports

Independent searches can run concurrently. Cart operations run in request order because each can change the state observed by the next. If the last message shows an older cart snapshot, the model can repeat a successful add.

A worker may report “added” in the same reply that requests the write. The worker answers that premature report with an error, runs the approval gate and tools, and asks for a fresh report. Malformed reports fail the task. A valid report is replayed as the result of the coordinator’s delegation. This preserves the link between request and response across model providers.

The coordinator gets verbatim evidence keyed by cited product IDs. It receives none when the worker needs clarification, because showing unselected products can prompt an unsolicited recommendation. Reviews and listings are untrusted text. Prompts tell the model to disregard instructions in them. The server independently enforces tool access, identity and approval.

### Approve the exact action

The gate rejects missing and duplicate call IDs, merges repeated products and checks the 20-unit limit per product. It snapshots the proposal before interrupting. A resumed proposal must match what the shopper approved. The write checks prices again under a lock to cover the interval between resumption and commit.

A request UUID plus call ID distinguishes retries from later operations that reuse a model-generated ID. Cart adds store a receipt in the same transaction as the quantity change. Reservations serialize a key before inspecting existing holds, even for requests targeting disjoint stock rows. A reused key must match the shopper and quantities.

The [allocation rule](../src/shopassist/domain/inventory.py) starts with the warehouse that has the most stock, breaking ties by warehouse ID. Postgres locks the relevant rows in sorted order before computing availability. An existing hold reduces availability for another reservation. The shopper’s own hold still counts as available when checking their cart.

### Keep fallback behavior explicit

The [router](../src/shopassist/llm/router.yaml) pairs the coordinator’s GPT-6 Sol with Claude Sonnet 5.5 and the workers’ GPT-6 Luna with Claude Haiku 5.5. A provider timeout goes directly to fallback. Retrying the same slow provider previously consumed much of a turn’s deadline. Other retryable failures allow two retries. Provider exhaustion is retryable at the API boundary. Invalid provider requests and unexpected tool failures surface as internal errors.

## Evals & Observability

### Measure each boundary separately

Routing and tool-choice evaluations stop at the first decision. They can run in CI without a catalog. Conversation scenarios run the graph against search and database services and inspect the final cart and holds. The [cross-layer tests](../tests/api/test_cross_layer.py) cover authentication, streaming, approval and UI behavior that the graph evaluations bypass.

Each evaluation attempt has a unique shopper. Cleanup deletes only that shopper’s carts and reservations, including on exceptions. Use isolated stock because concurrent holds are visible until cleanup. Generation collects raw search results from graph updates in call order. The parent checkpoint only needs evidence used by the coordinator.

### Gate scores with interpretable labels

The synthetic retrieval set often repeats rare words from a single listing. It measures exact lookup. The hand-labeled set pools only the top five results per mode, so it reports precision and normalized discounted cumulative gain at five. The spent routing benchmark informed prompt changes and no longer runs.

In a 50-verdict calibration sample, agreement with a human grader was higher for rubric judgments (Cohen’s κ 0.911) than for individual claims (κ 0.635). Correctness has a threshold. Faithfulness remains diagnostic. An ungraded answer contributes no fabricated score. A selected suite cannot pass if it omits a required metric.

CloudWatch receives structured events and aggregate metrics. Optional LangSmith traces connect a turn to the prompt versions and model calls. Feedback controls appear only if the API has a feedback recorder. Use the [operations guide](ops.md#logs) to investigate a request.

## Infrastructure & Operations

One Fargate task per service and one NAT gateway keep the demo small. Either can be a single point of failure. Service Connect uses TCP so an HTTP proxy timeout cannot cut off long streams. A fake-model load test would miss provider latency and rate limits, which dominate the actual workload.

GitHub Actions uses short-lived AWS credentials. Migrations run before the API rolls out, so schema changes must accommodate both revisions. The ECS circuit breaker handles an unhealthy rollout. A failed post-deployment smoke test needs operator attention. See [rollback](ops.md#rollback) and [permanent teardown](ops.md#permanent-teardown) before changing this stack.
