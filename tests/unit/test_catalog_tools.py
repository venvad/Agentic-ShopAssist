from dataclasses import replace

from shopassist.agents.tools.catalog_tools import (
    REVIEW_CHARS,
    SNIPPET_CHARS,
    entries_about,
    format_product,
    format_review,
)
from shopassist.domain.models import ReviewSnippet
from tests.fakes.ports import make_product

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


def test_review_line_has_asin_rating_and_text_cut_to_the_limit() -> None:
    review = ReviewSnippet("B0EAR00001", 4.0, "Great\nsound. " + "y" * 500)

    line = format_review(review)

    assert line.startswith("[B0EAR00001] ★4: Great sound. yyy")
    assert len(line) == len("[B0EAR00001] ★4: ") + REVIEW_CHARS


def test_entries_about_keeps_whole_entries_for_the_named_products_once() -> None:
    earbuds = replace(EARBUDS, title="Voltix Buds\n[2026] Pro")
    headphones = make_product("B0HDP00001", "Voltix Over-Ear 700", "129.00")
    products = "\n".join(format_product(p) for p in (earbuds, headphones))
    reviews = "\n".join(
        format_review(ReviewSnippet(asin, 5.0, "Great [really] battery"))
        for asin in (earbuds.asin, headphones.asin)
    )

    entries = entries_about([products, reviews, products, "No products found."], {earbuds.asin})

    assert entries == [format_product(earbuds), f"[{earbuds.asin}] ★5: Great [really] battery"]
