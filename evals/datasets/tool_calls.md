# Dataset card: `tool_calls.jsonl`

- **source:** synthetic
- **Size:** 84 rows: `qna` 41, `cart` 23, `inventory` 20. The smoke suite uses the first 60 rows: 20 of each agent, with every kind of qna task.
- **Row schema:** `{"agent": str, "task": str, "expected_tool": str, "expected_args_subset": {arg: value}}`. `task` is written the way the coordinator delegates (a short instruction, with ASINs when it already knows them).
- **Written by:** hand, on 2026-12-05, from products in the 1,000-product catalog (ASINs taken from `retrieval.jsonl`). The cart and inventory rows were added in M4.
- **Labeling method:** each row names the tool the worker should call first, and only the arguments a correct call must contain: `max_price` and `top_k` when the task states them, `asins` when the task names products, and `items` (ASIN and quantity; 1 when the task gives none) for `add_to_cart` and `reserve_items`, and `quantity` for `remove_from_cart` only when the task removes part of a product. Free text such as the search query is never checked. When the task gives the ASIN, the expected first call is the action itself, not a look at the cart or the stock first.
- **What it covers:**
  - qna: product search with no filter (12), with a price cap (10), with a result count (3), multi-item requests (3; checked for calling `search_products`, not parallel call count), review questions about named products (11, one comparing two products), and tasks too vague to act on, where the worker should report `needs_user_input` straight away (2).
  - cart: showing the cart (4), adding one or two products (9), removing a product (5), a removal without an ASIN that needs `get_cart` first (1), a vague task (1), and removing some units of a product (3, added in E1 after the smoke rows).
  - inventory: stock checks for one to three products (12), reservations of one or two products (7), and a vague task (1).
- **Scoring:** `tool_accuracy` = the first tool call is the expected tool. `argument_match` = that, and the calls to the expected tool together carry exactly the expected arguments: every expected one with its value, and nothing else except free text and result counts (`query`, `top_k`, and `WorkerResult`'s `summary` and `references`). List arguments may be split across parallel calls; items to add or reserve must match with their counts. Before E1 (2026-12-08) extra arguments and items passed, so older `argument_match` numbers aren't directly comparable.
- **Contents:** only tasks, tool names, arguments and product IDs. Brand and model names appear the way a shopper would type them; no product or review text is copied.
- **Review status:** needs human review. Check that each expected tool is the only reasonable first step, and add rows from real traces once they exist (M7).
