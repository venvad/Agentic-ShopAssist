# Dataset card: `turns.jsonl`

- **source:** synthetic
- **Size:** 21 rows across 9 kinds of turn. The suite runs only when named (`--suite-filter turns`), and smoke and full both run every row.
- **Row schema:** `{"kind": str, "messages": [str]}`. The messages are one conversation, sent in order on a new thread for a new shopper; only the last one is measured.
- **Written by:** hand, on 2026-12-07. The wording names product types, never brands or IDs, so the rows work on any electronics catalog.
- **Kinds:** `product_question` (a first-turn question), `follow_up_answer` (a question the conversation already answers), `add_after_search` and `find_and_add` (a cart add after a search, or in the same message), `cart_read`, `remove`, `stock_after_search`, `reserve`, and `off_topic`.
- **What it measures:** what one turn of each kind costs and how long it takes: LLM cost, tokens and calls (LiteLLM's figure for every model reply), Cohere rerank calls and their cost, and wall-clock time. The earlier messages set the scene, such as a search whose products a follow-up can name, or a cart to read or remove from; they aren't measured. Approvals are granted at once, so a gated turn (`add_after_search`, `find_and_add`, `reserve`) is measured through its resume and none of its time is a shopper's.
- **Labeling method:** none. There are no expected answers; the suite measures cost and latency and grades nothing.
- **Known limitations:** a few rows per kind, so per-kind figures are medians and maxima, not percentiles. A setup message that finds no product (for example, if the catalog has no portable SSDs) leaves its follow-up with nothing to act on; the report lists every row so such a row stands out. Each row runs as a temporary shopper whose cart and reservations are deleted in cleanup (including on errors). In LangSmith a row's trace includes its setup turns, so read the measured turn's cost and time from the `cost_usd` and `duration_s` scores, not LangSmith's latency and token columns.
- **Contents:** only shopper messages. No product or review text.
- **Review status:** no row-by-row review yet. It would check that each setup message finds products in the catalog under test.
