"""`generate-seed --kind generation`: the answer-quality questions.

The first generation set asked each question to name its product and to be answerable from
its listing, so 73 of 100 questions gave their product away and none tested comparisons,
missing details or mixed reviews. Here each question follows up on products just shown, so it
needn't name them, and the writer sees only what its slice needs:
- fact: the kind of product and one detail from its listing, not the title;
- comparison: two products from the same leaf category, closest in price;
- missing_spec: the whole listing, to find a detail it doesn't give; the words a mention would
  use must appear in neither the listing nor any indexed review, or the draft is rejected;
- mixed_reviews: buyers' reviews of one product, some of 4 stars or more and some of 2 or
  fewer, to find an aspect they disagree on.

Every draft goes through the leak check (`evals.seed.leak`); a rejected draft goes back with
the reason, up to `LEAK_REWRITES` times, and the product is dropped if it still fails. The
writer also writes each row's rubric, so rows need a person's review before they're trusted.
"""

import asyncio
import json
import random
from collections import defaultdict
from collections.abc import Awaitable, Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from openai import AsyncOpenAI
from pydantic import BaseModel

from evals.evaluators.generation import GenerationRow, Slice
from evals.seed import CONCURRENCY, LEAK_REWRITES, leak, words
from shopassist.agents.tools.catalog_tools import CUT_MARK, format_details
from shopassist.domain.models import Product
from shopassist.ingestion.loaders import Review

QUESTION_SAMPLE_SEED = 2029
# Shares of the set; fact and mixed_reviews test the two sources qna reads.
SLICE_SHARES: dict[Slice, float] = {
    "fact": 0.3,
    "comparison": 0.25,
    "missing_spec": 0.2,
    "mixed_reviews": 0.25,
}
MIN_FEATURES = 3  # a listing with fewer bullets has little to ask about, or to leave out
MIN_REVIEW_CHARS = 100  # shorter reviews rarely say what they liked or didn't
GOOD_STARS = 4  # a review at or above this is praise
BAD_STARS = 2  # at or below, a complaint
REVIEWS_PER_SIDE = 3
REVIEW_EXCERPT_CHARS = 600
# The first draft asked 16 of 25 comparisons about price, which the shown list already gives.
PRICE_WORDS = frozenset({"cheaper", "cheapest", "cost", "costs", "price", "pricier", "expensive"})

INSTRUCTIONS = """\
You write test questions for the chat assistant of an online electronics shop. The shopper has
just been shown one or two products and asks a follow-up in one sentence of plain shopper
language. Never name the products, their brand or their model: refer to them as "it", "this
one" or "these two". Also write a rubric: one sentence saying what a right answer does, which a
grader will check the assistant's reply against. Set `usable` to false only when the task can't
be done with what you're given. Leave `absent_terms` empty unless asked for it."""

SLICE_TASKS: dict[Slice, str] = {
    "fact": (
        "Ask about this detail without quoting it word for word. The rubric states, briefly, the "
        "one fact that answers the question; a reply needn't repeat the rest of the detail."
    ),
    "comparison": (
        "Ask which of the two is better on one spec or feature both listings state, not on "
        "taste and not on price, which the shopper already sees. The rubric names the one that "
        "wins by brand or short name and the fact that decides it."
    ),
    "missing_spec": (
        "Ask about one detail a shopper would care about for this kind of product that the "
        "listing doesn't give. In `absent_terms`, list 2 to 5 words or short phrases a listing "
        "or review would use if it did give it. The rubric: the reply says the listing doesn't "
        "give that detail, without guessing a value."
    ),
    "mixed_reviews": (
        "Find one aspect (comfort, battery life, sound, fit, durability and the like) on which "
        "the good reviews and the bad reviews disagree, and ask what buyers say about it. The "
        "rubric: the reply reports at least one positive experience and at least one complaint "
        "about that aspect. Name the aspect only, never the particular praise or complaints in "
        "these reviews: the assistant may find other reviews that say the same. Set `usable` "
        "to false if the reviews don't disagree on any one aspect."
    ),
}


class Question(BaseModel):
    usable: bool
    question: str
    rubric: str
    absent_terms: list[str]


type QuestionWriter = Callable[[str], Awaitable[Question]]


@dataclass(frozen=True, slots=True)
class Seed:
    """One row to draft: its slice, its products and what the writer gets to see."""

    slice: Slice
    products: tuple[Product, ...]
    prompt: str
    # Everything the listing and indexed reviews say, for the missing_spec check.
    known_text: str = ""


def plan_seeds(
    products: Mapping[str, Product],
    reviews: Mapping[str, Sequence[Review]],
    leaves: Mapping[str, str],
    count: int,
) -> list[Seed]:
    """`count` seeds split by `SLICE_SHARES`, each product used once, interleaved by slice so
    any prefix of the set (the smoke suite's) covers every slice. The same every run.

    Only products in `leaves` (the raw catalog) are used.
    """
    rng = random.Random(QUESTION_SAMPLE_SEED)  # noqa: S311 - sampling, not security
    pool = [products[asin] for asin in sorted(products) if asin in leaves]
    rng.shuffle(pool)
    targets = {name: round(share * count) for name, share in SLICE_SHARES.items()}
    targets["fact"] += count - sum(targets.values())
    by_leaf: dict[str, list[Product]] = defaultdict(list)
    for product in pool:
        if product.price is not None and leaves[product.asin]:
            by_leaf[leaves[product.asin]].append(product)
    used: set[str] = set()
    by_slice: dict[Slice, list[Seed]] = {}
    for name in SLICE_SHARES:
        seeds = by_slice.setdefault(name, [])
        for product in pool:
            if len(seeds) >= targets[name]:
                break
            if product.asin in used:
                continue
            kind = leaves.get(product.asin) or product.category or "electronics"
            seed = _seed(name, product, kind, reviews.get(product.asin, []), by_leaf, used)
            if seed is not None:
                seeds.append(seed)
                used.update(p.asin for p in seed.products)
    ordered: list[Seed] = []
    queues = [list(by_slice[name]) for name in SLICE_SHARES]
    while any(queues):
        ordered += [queue.pop(0) for queue in queues if queue]
    return ordered


def _visible_features(product: Product) -> list[str]:
    """Feature bullets that fit before `get_product_details` truncates the listing."""
    details = format_details(product)
    return [f for f in product.features if " ".join(f.split()) in details]


def _seed(
    name: Slice,
    product: Product,
    kind: str,
    reviews: Sequence[Review],
    by_leaf: Mapping[str, list[Product]],
    used: Collection[str],
) -> Seed | None:
    """`product`'s seed for slice `name`, or None if it doesn't suit that slice."""
    if (
        name == "fact"
        and len(product.features) >= MIN_FEATURES
        and (visible := _visible_features(product))
    ):
        detail = random.Random(product.asin).choice(visible)  # noqa: S311 - sampling
        return Seed(name, (product,), _task(f"Kind of product: {kind}\nOne detail: {detail}", name))
    if name == "comparison" and (other := _neighbour(product, by_leaf.get(kind, []), used)):
        # Show the writer only what `get_product_details` shows the agent (truncated at
        # DETAIL_CHARS), so rubrics never demand specs past the truncation cutoff.
        listing = "\n\n".join(
            f"Product {i}:\n{format_details(p)}" for i, p in enumerate((product, other), 1)
        )
        return Seed(name, (product, other), _task(listing, name))
    if (
        name == "missing_spec"
        and len(product.features) >= MIN_FEATURES
        and CUT_MARK not in (details := format_details(product))
    ):
        known = " ".join([_listing(product), *(f"{r.title} {r.text}" for r in reviews)])
        listing = f"Kind of product: {kind}\n{details}"
        return Seed(name, (product,), _task(listing, name), known.lower())
    if name == "mixed_reviews" and (excerpts := _mixed_excerpts(reviews)):
        return Seed(name, (product,), _task(f"Kind of product: {kind}\n\n{excerpts}", name))
    return None


def _neighbour(
    product: Product, same_leaf: Sequence[Product], used: Collection[str]
) -> Product | None:
    """The unused product of the same leaf category closest in price, if there is one."""
    if product.price is None:
        return None
    price = product.price
    others = [p for p in same_leaf if p.asin != product.asin and p.asin not in used]
    return min(others, key=lambda p: abs((p.price or 0) - price), default=None)


def _mixed_excerpts(reviews: Sequence[Review]) -> str | None:
    """The most helpful long reviews on each side, or None if one side has none."""
    long = [r for r in reviews if len(r.text) >= MIN_REVIEW_CHARS]
    good = [r for r in long if r.rating >= GOOD_STARS][:REVIEWS_PER_SIDE]
    bad = [r for r in long if r.rating <= BAD_STARS][:REVIEWS_PER_SIDE]
    if not good or not bad:
        return None
    return "\n\n".join(
        f"Review ({r.rating:.0f} stars): {r.text[:REVIEW_EXCERPT_CHARS]}" for r in good + bad
    )


def leaf_categories(products_path: Path) -> dict[str, str]:
    """Each product's most specific category ("" if it has none) from the raw catalog file;
    Postgres keeps only the top-level one, too broad to find similar products ("Computers &
    Accessories" has 425). Its keys are the real catalog: a local database can also hold the
    integration tests' fixture products.
    """
    leaves: dict[str, str] = {}
    for line in products_path.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        categories = row.get("categories") or [""]
        leaves[row["parent_asin"]] = categories[-1]
    return leaves


def _listing(product: Product) -> str:
    price = f"${product.price:.2f}" if product.price is not None else "no price"
    return (
        f"Title: {product.title}\nPrice: {price}\n"
        f"Features: {'; '.join(product.features)}\n"
        f"Description: {product.description or ''}"
    )


def _task(material: str, name: Slice) -> str:
    return f"{material}\n\n{SLICE_TASKS[name]}"


def problem(draft: Question, seed: Seed, doc_freq: Mapping[str, int]) -> str | None:
    """Why the draft can't be used, or None. A draft the writer marked unusable isn't sent back."""
    if seed.slice == "comparison" and words(draft.question) & PRICE_WORDS:
        return "it compares prices, which the shopper already sees"
    for product in seed.products:
        if reason := leak(draft.question, product, doc_freq):
            return f"the question gives the product away: {reason}"
    if seed.slice == "missing_spec":
        if not draft.absent_terms:
            return "`absent_terms` is empty"
        mentioned = [t for t in draft.absent_terms if t.lower() in seed.known_text]
        if mentioned:
            return f"the listing or reviews do mention it: {', '.join(mentioned)}"
    return None


async def draft_questions(
    seeds: Sequence[Seed], write: QuestionWriter, doc_freq: Mapping[str, int]
) -> list[GenerationRow | None]:
    """One row per seed, or None for a seed the writer couldn't use or whose drafts all failed."""
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def one(seed: Seed) -> GenerationRow | None:
        async with semaphore:
            draft = await write(seed.prompt)
            for _ in range(LEAK_REWRITES):
                reason = problem(draft, seed, doc_freq)
                if not draft.usable or reason is None:
                    break
                draft = await write(
                    f"{seed.prompt}\n\nYour draft {draft.question!r} can't be used: {reason}. "
                    "Write a different one."
                )
        if not draft.usable or problem(draft, seed, doc_freq):
            return None
        return GenerationRow(
            slice=seed.slice,
            question=draft.question,
            context_asins=[p.asin for p in seed.products],
            rubric=draft.rubric,
        )

    return await asyncio.gather(*(one(seed) for seed in seeds))


def openai_question_writer(client: AsyncOpenAI, model: str) -> QuestionWriter:
    """Calls `model` at high reasoning effort, as the spec prescribes for seed data."""

    async def write(prompt: str) -> Question:
        response = await client.responses.parse(
            model=model.removeprefix("openai/"),  # the OpenAI SDK wants the bare model name
            instructions=INSTRUCTIONS,
            input=prompt,
            text_format=Question,
            reasoning={"effort": "high"},
        )
        if response.output_parsed is None:
            msg = "the seed model returned nothing"
            raise ValueError(msg)
        return response.output_parsed

    return write
