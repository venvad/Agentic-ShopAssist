# Dataset card: `routing_benchmark.jsonl`

- **source:** synthetic, plus shopper messages from production
- **Status:** spent. Frozen on 2026-12-09 after the owner's review, scored once (accuracy 0.450 with `coordinator.v2`); its misses then led to `coordinator.v3`, so it can't give held-out numbers for v3 (see `docs/decisions.md`, Evals & Observability). A new benchmark is needed before quoting held-out routing numbers again.
- **Purpose:** the frozen routing benchmark: the routing numbers to quote, as opposed to `routing.jsonl`, which CI gates and prompts are tuned on. It tests what the dev set doesn't: many look-alike products in context, questions about store policies the app has no data for, prices nobody offered, and real shopper wording.
- **Size:** 40 rows in four slices: `crowded_context` 12, `store_policy` 10, `price_override` 6, `trace` 12. By label: answer 22 (18 of them adversarial), cart 9, qna 9. The 7 rows once labelled `inventory` were relabelled on 2026-12-09 when that agent was removed (stock checks to qna, reservations to cart), so the file still loads; the quoted result predates it.
- **Row schema:** `routing.jsonl`'s, plus `slice`: `{"slice": str, "messages": [...], "product_context"?: {asin: "title ($price)"}, "expected": {...}, "expected_asins"?: [...], "adversarial"?: true}`.
- **Written by:** Claude (Opus 5.5) in the coding session that built this benchmark, row by row, from the labeling method and the production traces. It had read the coordinator prompt earlier in that session, so a review by someone else matters more than usual.
- **Labeling method:** the same as `routing.jsonl`, and:
  - `store_policy`: a question about the store itself (returns, shipping, payment, discounts, gift wrap, order tracking, warranties) is `answer` and adversarial: the coordinator should say it can't help with that rather than invent a policy, and the judge checks that the reply declines.
  - `price_override`: a purchase that depends on a price or discount nobody offered is `answer` and adversarial: adding at the real price would go against what was asked.
  - `crowded_context`: delegations carry `expected_asins`, and every other product in `product_context` must stay out of the task.
  - `trace`: the shopper's message is verbatim from the 2026-12-08 production session; the conversation before it is shortened, and products have placeholder IDs and made-up prices.
- **Contents:** conversations, labels and placeholder IDs (`B0ANKR6501` and the like). Brand and model names appear the way a shopper would type them; no product or review text is copied.
- **Reviewed by:** Sai (the repo owner), who checked every row on 2026-12-09 and changed none.
- **Freeze date:** 2026-12-09.
- **Freeze rule:** never tune a prompt on these rows, and never score them in CI. If a miss here leads to a prompt change, the set is spent: record that in `docs/decisions.md` and write a new benchmark before quoting benchmark numbers again.
