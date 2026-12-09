# Dataset card: `routing_holdout.jsonl`

- **source:** synthetic
- **Status:** spent (frozen on 2026-12-05, scored over 3 runs, then spent when `coordinator.v1.jinja` was updated to allow answering from earlier conversation turns; see `docs/decisions.md`).
- **Purpose:** a held-out set for the routing suite, written independently of the coordinator prompt, to check the M4 dev-set numbers (`routing.jsonl` was written by the same author as the prompt and the prompt was tuned on it).
- **Size:** 60 rows: delegate to qna 18, cart 15, inventory 13, answer directly 14.
- **Row schema:** the same as `routing.jsonl`: `{"messages": [...], "product_context"?: {asin: "title ($price)"}, "expected": {"action": "delegate"|"answer", "agent"?: ...}}`.
- **Written by:** Claude Haiku 4.5 (`claude-haiku-4-5-20251001`), drafted on 2026-12-05 via the Anthropic API. Its brief held only the row schema, the labeling method below, the three agents' one-line descriptions and the target mix. It never saw the coordinator or worker prompts or the dev rows.
  - It drafted one label at a time. An automatic check sent back structural problems only, never label judgments: the conversation must end with the shopper, a single message must have no `product_context`, placeholder ASINs must have the right form, and each batch must have the right row count. Haiku revised its own rows until the check passed. Extra rows were cut from the end of each batch, and the set was shuffled with a fixed seed.
  - A first review checked the draft against the labeling method. It flagged 11 rows: product requests naming no known product but labeled inventory, and "thanks" replies after the assistant had promised an action. It also noted that every answer row ended with a bare "thanks". Haiku redrafted those 11 rows and all 14 answer rows, keeping each row's label, until no flags remained.
- **Reviewed by:** Venkata Vadrevu (the repo owner), who approved the redrafted rows on 2026-12-05.
- **Labeling method:** the same as `routing.jsonl`, plus one rule for mixed intents: the label is the step the others depend on; when both parts are about known products and independent, it is the part asked for first.
- **What it covers:** casual, misspelled and lowercase messages; vague references ("the cheaper one", "the third one you showed", "the anker one"); missing quantities; follow-ups with several similar products in `product_context`; borderline answer-vs-delegate rows (review or feature questions when only titles and prices were shown). No adversarial or off-topic rows (M6).
- **Contents:** only conversations, labels and made-up placeholder IDs (`B0ANKR0001` and the like). Brand and model names appear the way a shopper would type them; no product or review text is copied.
- **Freeze date:** 2026-12-05, before the first scored run.
- **Freeze rule:** never tune a prompt on these rows. Score the set only to measure. If a miss here leads to a prompt change, the set is spent: record that in `docs/decisions.md` and write a new held-out set before quoting held-out numbers again. Fixing a mislabeled row is allowed only before the first scored run.
