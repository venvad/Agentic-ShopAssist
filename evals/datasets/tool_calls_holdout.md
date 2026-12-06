# Dataset card: `tool_calls_holdout.jsonl`

- **source:** synthetic
- **Status:** spent (frozen on 2026-12-05, scored over 3 runs, then spent when `inventory.v1.jinja` was updated to default a missing reservation quantity to 1; see `docs/decisions.md`).
- **Purpose:** a held-out set for the tool_calls suite, written independently of the worker prompts, to check the M4 dev-set numbers (the cart and inventory prompts were tuned on `tool_calls.jsonl`).
- **Size:** 45 rows: `qna` 15, `cart` 15, `inventory` 15.
- **Row schema:** the same as `tool_calls.jsonl`: `{"agent": str, "task": str, "expected_tool": str, "expected_args_subset": {arg: value}}`.
- **Written by:** Claude Haiku 4.5 (`claude-haiku-4-5-20251001`), drafted on 2026-12-05 via the Anthropic API. Its brief held only the row schema, the labeling method below, the tool names and arguments, the target mix, and 40 catalog ASINs with rough descriptions. The ASINs come from `retrieval.jsonl` and none of them appears in `tool_calls.jsonl`. It never saw the worker prompts or the dev rows.
  - It drafted one agent at a time. An automatic check sent back structural problems only, never label judgments: each tool must belong to its agent, ASINs must come from the given list, expected arguments must name only ASINs the task gives, and each batch must have the right row count. Haiku revised its own rows until the check passed. The set was shuffled with a fixed seed.
  - A first review checked the draft against the labeling method. It flagged 4 rows: a removal without an ASIN labeled `needs_user_input` instead of `get_cart`, two tasks that told the worker to ask for clarification, and a wrong product name. Haiku redrafted those rows, keeping each row's agent.
- **Reviewed by:** Venkata Vadrevu (the repo owner), who approved the redrafted rows on 2026-12-05.
- **Labeling method:** the same as `tool_calls.jsonl`. The first tool the worker should call, and only the arguments a correct call must contain (`max_price` / `top_k` when stated, `asins` / `asin` when the task names products, `items` with quantity 1 when none is given, `{"status": "needs_user_input"}` for vague tasks). A removal without an ASIN expects `get_cart`. The inventory worker can't search, so a request naming no identifiable product expects `needs_user_input`.
- **What it covers:**
  - qna: searches without filters, with typos and casual wording; searches with a price cap or a result count; review questions about one or two named products; vague tasks.
  - cart: show cart / total; adds of one to three products, with and without a stated quantity; removals with and without an ASIN; vague tasks.
  - inventory: stock checks for one to three products; reservations of one or two products, with and without a quantity; vague tasks.
  - No quantity-change tasks (there is no tool for it) and no adversarial or off-topic rows (M6).
- **Contents:** only tasks, tool names, arguments and product IDs. Product names are short loose names; no product or review text is copied.
- **Freeze date:** 2026-12-05, before the first scored run.
- **Freeze rule:** never tune a prompt on these rows. Score the set only to measure. If a miss here leads to a prompt change, the set is spent: record that in `docs/decisions.md` and write a new held-out set before quoting held-out numbers again. Fixing a mislabeled row is allowed only before the first scored run.
