from dataclasses import replace

from shopassist.agents.tools.catalog_tools import (
    REVIEW_CHARS,
    SNIPPET_CHARS,
    format_product,
    format_review,
)
from shopassist.domain.models import ReviewSnippet
from tests.fakes.ports import make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")


def test_product_line_has_asin_price_rating_and_features_when_there_is_no_description() -> None:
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
