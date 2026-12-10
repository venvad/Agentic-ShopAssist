from dataclasses import replace

from shopassist.agents.tools.catalog_tools import (
    CUT_MARK,
    DETAIL_CHARS,
    REVIEW_CHARS,
    REVIEW_CUT_MARK,
    SNIPPET_CHARS,
    entries_about,
    format_details,
    format_product,
    format_review,
    get_product_details,
)
from shopassist.domain.models import ReviewSnippet
from tests.fakes.context import fake_context
from tests.fakes.ports import FakeCatalog, FakeIndex, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")


def test_product_line_uses_features_when_description_is_missing() -> None:
    assert format_product(EARBUDS) == (
        "[B0EAR00001] Voltix Buds Pro | $49.99 | ★4.5 (120)\n  Bluetooth 5.3; 30 hour battery"
    )


def test_unpriced_and_unrated_products_say_so() -> None:
    product = replace(EARBUDS, price=None, avg_rating=None, features=())

    assert (
        format_product(product) == "[B0EAR00001] Voltix Buds Pro | price unavailable | no ratings"
    )


def test_description_snippet_is_one_line_and_cut_to_the_limit() -> None:
    product = replace(EARBUDS, description="Small\n\nand light. " + "x" * 500)

    snippet = format_product(product).split("\n")[1]

    assert snippet.startswith("  Small and light. xxx")
    assert len(snippet) == len("  ") + SNIPPET_CHARS


def test_review_line_has_asin_rating_title_and_text_cut_to_the_limit() -> None:
    review = ReviewSnippet("B0EAR00001", 4.0, "Cracked\nin 3 weeks", "Great\nsound. " + "y" * 900)

    line = format_review(review)

    prefix = '[B0EAR00001] ★4 "Cracked in 3 weeks": '
    assert line.startswith(prefix + "Great sound. yyy")
    assert line.endswith(REVIEW_CUT_MARK)
    assert len(line) == len(prefix) + REVIEW_CHARS + len(REVIEW_CUT_MARK)


def test_a_short_review_without_a_title_is_shown_whole() -> None:
    review = ReviewSnippet("B0EAR00001", 5.0, " ", "Battery lasts a week.")

    assert format_review(review) == "[B0EAR00001] ★5: Battery lasts a week."


def test_entries_about_keeps_whole_entries_for_the_named_products_once() -> None:
    earbuds = replace(EARBUDS, title="Voltix Buds\n[2026] Pro")
    headphones = make_product("B0HDP00001", "Voltix Over-Ear 700", "129.00")
    products = "\n".join(format_product(p) for p in (earbuds, headphones))
    reviews = "\n".join(
        format_review(ReviewSnippet(asin, 5.0, "Five\n[stars]", "Great [really] battery"))
        for asin in (earbuds.asin, headphones.asin)
    )

    entries = entries_about([products, reviews, products, "No products found."], {earbuds.asin})

    assert entries == [
        format_product(earbuds),
        f'[{earbuds.asin}] ★5 "Five [stars]": Great [really] battery',
    ]


def test_details_give_every_feature_and_the_description_and_mark_a_cut_listing() -> None:
    product = replace(EARBUDS, description="Small\nand light. " + "z" * 5000)

    header, listing = format_details(product).split("\n")

    assert header == "[B0EAR00001] Voltix Buds Pro | $49.99 | ★4.5 (120)"
    assert listing.startswith(
        "  Features: Bluetooth 5.3; 30 hour battery | Description: Small and light. zzz"
    )
    assert listing.endswith("z" + CUT_MARK)
    assert len(listing) == len("  ") + DETAIL_CHARS + len(CUT_MARK)
    # A listing that fits is shown whole, with no mark.
    assert CUT_MARK not in format_details(EARBUDS)


async def test_get_product_details_reads_listings_by_asin_and_flags_unknown_ones() -> None:
    context = fake_context(FakeIndex([]), FakeCatalog([EARBUDS]))

    message = await get_product_details.ainvoke(
        {
            "type": "tool_call",
            "id": "c1",
            "name": "get_product_details",
            "args": {"asins": [EARBUDS.asin, "B0MISSING1"]},
        },
        context.to_config(),
    )

    assert message.content == f"{format_details(EARBUDS)}\n[B0MISSING1] not in the catalog"
    assert message.artifact == {"asins": [EARBUDS.asin]}
    # The coordinator's evidence picks the listing out by ASIN, like a search result.
    assert entries_about([message.content], {EARBUDS.asin}) == [format_details(EARBUDS)]
