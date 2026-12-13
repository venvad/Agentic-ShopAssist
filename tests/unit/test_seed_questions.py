from decimal import Decimal

from evals.seed import document_frequency
from evals.seed_questions import (
    Question,
    Seed,
    _neighbour,
    draft_questions,
    plan_seeds,
    problem,
)
from shopassist.domain.models import Product
from shopassist.ingestion.loaders import Review

FEATURES = ("Bluetooth 5.3", "30 hour battery", "USB-C charging")


def _product(asin: str, title: str, price: str = "49.99") -> Product:
    return Product(
        asin=asin,
        title=title,
        features=FEATURES,
        description=None,
        category="All Electronics",
        price=Decimal(price),
        image_url=None,
        avg_rating=None,
        rating_count=None,
    )


def _review(asin: str, rating: float, text: str) -> Review:
    return Review(f"r-{asin}-{rating}", asin, rating, "title", text, 0, 0)


def test_seeds_follow_the_slice_shares_and_interleave_so_a_prefix_has_every_slice() -> None:
    products = {
        f"B0P{i:02}": _product(f"B0P{i:02}", f"Speaker {i}", f"{10 + i}.00") for i in range(40)
    }
    leaves = dict.fromkeys(products, "Portable Speakers")
    long_text = "x" * 120
    reviews = {
        asin: [_review(asin, 5, long_text), _review(asin, 1, long_text)] for asin in products
    }

    fixture = _product("B0FIX00001", "Fixture speaker")  # in the database, not the catalog file
    seeds = plan_seeds({**products, fixture.asin: fixture}, reviews, leaves, 20)

    assert [s.slice for s in seeds].count("fact") == 6
    assert [s.slice for s in seeds].count("comparison") == 5
    assert [s.slice for s in seeds].count("missing_spec") == 4
    assert [s.slice for s in seeds].count("mixed_reviews") == 5
    assert {s.slice for s in seeds[:4]} == {"fact", "comparison", "missing_spec", "mixed_reviews"}
    used = [p.asin for s in seeds for p in s.products]
    assert len(used) == len(set(used))  # each product once
    assert fixture.asin not in used
    # The writer never sees the fact's title, so the question can't copy it.
    fact = next(s for s in seeds if s.slice == "fact")
    assert fact.products[0].title not in fact.prompt
    assert plan_seeds({**products, fixture.asin: fixture}, reviews, leaves, 20) == seeds


def test_a_comparison_pairs_the_closest_priced_unused_product_of_the_same_leaf() -> None:
    a, near, nearer = (
        _product("B0A", "A", "20.00"),
        _product("B0B", "B", "23.00"),
        _product("B0C", "C", "21.00"),
    )

    assert _neighbour(a, [a, near, nearer], used=set()) == nearer
    assert _neighbour(a, [a, near, nearer], used={"B0C"}) == near
    assert _neighbour(a, [a], used=set()) is None


def test_mixed_reviews_need_long_reviews_on_both_sides() -> None:
    p = _product("B0M", "M")
    one_sided = {"B0M": [_review("B0M", 5, "x" * 120), _review("B0M", 4, "y" * 120)]}

    seeds = plan_seeds({"B0M": p}, one_sided, {"B0M": ""}, 4)

    assert [s.slice for s in seeds] == ["fact"]


DOC_FREQ = document_frequency([_product("B0Z", "Zorbix Speaker"), _product("B0Y", "Other Speaker")])
MISSING = Seed("missing_spec", (_product("B0Z", "Zorbix Speaker"),), "prompt", "bluetooth 5.3 ipx7")


def _q(question: str, absent: list[str] | None = None, usable: bool = True) -> Question:
    return Question(usable=usable, question=question, rubric="r", absent_terms=absent or [])


def test_a_missing_spec_the_listing_or_reviews_mention_is_rejected() -> None:
    assert problem(_q("Is it waterproof?", ["waterproof", "ipx7"]), MISSING, DOC_FREQ) == (
        "the listing or reviews do mention it: ipx7"
    )
    assert problem(_q("Is it waterproof?"), MISSING, DOC_FREQ) == "`absent_terms` is empty"
    assert problem(_q("Does it weigh much?", ["weight", "ounces"]), MISSING, DOC_FREQ) is None


def test_a_question_naming_its_product_is_rejected() -> None:
    reason = problem(_q("Is the zorbix loud?", ["loud"]), MISSING, DOC_FREQ)

    assert reason is not None
    assert reason.startswith("the question gives the product away")


async def test_drafts_are_sent_back_with_the_reason_and_unusable_ones_are_dropped() -> None:
    prompts: list[str] = []
    replies = iter([_q("Is the zorbix heavy?", ["weight"]), _q("Is it heavy?", ["weight"])])

    async def write(prompt: str) -> Question:
        prompts.append(prompt)
        return next(replies)

    async def unusable(prompt: str) -> Question:
        return _q("", usable=False)

    [row] = await draft_questions([MISSING], write, DOC_FREQ)
    [dropped] = await draft_questions([MISSING], unusable, DOC_FREQ)

    assert row is not None
    assert (row.slice, row.question, row.context_asins) == ("missing_spec", "Is it heavy?", ["B0Z"])
    assert "gives the product away" in prompts[1]
    assert dropped is None


def test_a_comparison_on_price_is_rejected() -> None:
    pair = Seed("comparison", (_product("B0Z", "Zorbix Speaker"), _product("B0Y", "Y")), "p")

    assert problem(_q("Which of these two costs less?"), pair, DOC_FREQ) == (
        "it compares prices, which the shopper already sees"
    )
    assert problem(_q("Which of these two is louder?"), pair, DOC_FREQ) is None


def test_cut_listings_are_truncated_for_comparisons_and_skipped_for_missing_spec() -> None:
    long_tail = "hidden_ipx5_spec"
    long_features = ("a" * 1100, "b" * 1100, f"Ends with {long_tail}")
    long_product = Product(
        asin="B0LONG0001",
        title="Long Listing Earbuds",
        features=long_features,
        description=None,
        category="All Electronics",
        price=Decimal("29.99"),
        image_url=None,
        avg_rating=None,
        rating_count=None,
    )
    peer = _product("B0PEER0001", "Short Listing Earbuds", "29.99")
    products = {long_product.asin: long_product, peer.asin: peer}
    leaves = dict.fromkeys(products, "Earbuds")

    seeds = plan_seeds(products, {}, leaves, 10)

    # A cut listing is never chosen for missing_spec, and its tail past DETAIL_CHARS never
    # appears in fact or comparison prompts.
    for seed in seeds:
        assert long_tail not in seed.prompt
        if seed.slice == "missing_spec":
            assert long_product not in seed.products
