# Dataset card: `routing.jsonl`

- **source:** synthetic
- **Size:** 60 rows: delegate to qna 20, cart 14, inventory 13, answer directly 13. The smoke suite uses the first 60, so today it runs every row. The full suite needs at least 120: rows from real traces (M7) and the adversarial rows (M6) will add to it.
- **Row schema:** `{"messages": [{"role": "user"|"assistant", "content": str}], "product_context"?: {asin: "title ($price)"}, "expected": {"action": "delegate"|"answer", "agent"?: "qna"|"cart"|"inventory"}, "expected_asins"?: [asin]}`. The conversation ends with the shopper's message. `product_context` holds the products earlier turns showed, as the graph would hold them. When `expected_asins` is set on a follow-up delegation, the evaluator also verifies that `Delegate.task` includes those ASINs and no other ASIN from `product_context`.
- **Written by:** hand, on 2026-12-05.
- **Labeling method:** the expected first decision of the coordinator.
  - qna: product questions and requests that name no ASIN yet, including chained ones such as "find a hub and add it to my cart" (qna must find the product first).
  - cart / inventory: requests about the cart, or about stock of products whose ASINs are known (given by the shopper or in `product_context`).
  - answer: greetings, thanks, and questions the conversation already answers.
- **What it covers:** 42 single messages and 18 multi-turn follow-ups ("add that to my cart", "is it in stock?", "reserve the Razer one"), each with the `product_context` of the products shown before.
- **Contents:** only conversations, labels and placeholder product IDs. The assistant messages and the IDs in `product_context` (`B0MICE0001` and the like) are made up; brand and model names appear the way a shopper would type them. No product or review text is copied.
- **Review status:** needs human review. Ambiguous rows (where two first steps are both reasonable) should be reworded or dropped; two rows ask about a price already in the conversation and are labeled `answer`.
