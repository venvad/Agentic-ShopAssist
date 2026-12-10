# Dataset card: `retrieval_needs.jsonl`

- **source:** hand-labelled
- **Size:** 37 queries, 213 graded products (152 graded 2, 61 graded 1).
- **Row schema:** `{"query": str, "relevant": {asin: grade}}`, the same as `retrieval.jsonl`. Grade 2: the product fits what the query asks for. Grade 1: the right kind of product, but it misses something the query asks for. A product not listed was graded 0 or never judged.
- **Purpose:** how well search answers a shopper's need ("quiet keyboard for a shared office") when the query names no brand or model. `retrieval.jsonl` can't show this: most of its queries contain a word only one product has.
- **Queries written by:** Claude, in a coding session on 2026-12-09, from the kinds of product the catalog holds (counts of product types in titles), not from any one listing. 40 were written. 3 were dropped because nothing returned was relevant and a title search found no such product in the catalog (drop-proof phone cases, podcast microphones, clip-on microphones).
- **Labeling method:** each query was run through `dense`, `hybrid` and `hybrid_rerank`, and the top 5 of each mode were pooled: 303 products across the 40 drafted queries (276 across the 37 kept, 5 to 11 per query). The project owner graded every one 0, 1 or 2 by hand, reading the full listing (title, every feature bullet, description). Products were shuffled within a query, so the grader couldn't see the rank or the mode.
- **What to quote:** `precision_at_5` and `ndcg_at_5`. Every mode's top 5 was judged, so these are exact for the rankings at labelling time. Run with `python -m evals.cli run --suite-filter retrieval_needs`.
- **Known limitations:**
  - Products outside the pooled top 5 were never judged, so `recall_at_5`, `recall_at_10`, `mrr` and `ndcg_at_10` treat them as misses and count recall against the pooled relevant products only. Don't quote them.
  - A mode whose ranking changes after labelling may return an unjudged product, which scores as a miss. This already happened: the reranked order moved for one query between labelling and the first scored run (0.838 at labelling, 0.832 scored).
  - `precision_at_5` is capped by the catalog: a query with one fitting product can't score above 0.2. `ndcg_at_5` doesn't have that cap.
  - 37 queries can't separate the modes. The 95% interval on `hybrid_rerank` minus `dense` is −0.03 to +0.06 for `ndcg_at_5` (paired bootstrap).
  - One grader, and the queries are short phrases written for this set, not queries the qna agent wrote.
- **Contents:** queries, product IDs and grades. No listing or review text is copied; the graded listing text stays in the git-ignored `evals/out/`.
- **Review status:** labelled by the owner, 2026-12-09.
