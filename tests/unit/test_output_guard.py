"""Product IDs in an answer become product names; everything else is left alone."""

import pytest

from shopassist.agents.output_guard import replace_asins

TITLES = {"B0EAR00001": "Voltix Buds Pro", "B0HDP00001": "Voltix Over-Ear 700"}


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Want B0EAR00001 in your cart?", "Want Voltix Buds Pro in your cart?"),
        (
            "B0EAR00001 and B0HDP00001 are in stock.",
            "Voltix Buds Pro and Voltix Over-Ear 700 are in stock.",
        ),
        ("The Voltix Buds Pro (B0EAR00001) cost $49.99.", "The Voltix Buds Pro cost $49.99."),
        ("The Voltix Buds Pro (ASIN: B0EAR00001) cost $49.99.", "The Voltix Buds Pro cost $49.99."),
        (
            "Found:\n- [B0EAR00001] Voltix Buds Pro\n- [B0HDP00001] Voltix Over-Ear 700",
            "Found:\n- Voltix Buds Pro\n- Voltix Over-Ear 700",
        ),
        ("[B0EAR00001] Voltix Buds Pro | $49.99", "Voltix Buds Pro | $49.99"),
    ],
)
def test_ids_become_titles_or_are_dropped_beside_a_name(text: str, expected: str) -> None:
    assert replace_asins(text, TITLES) == expected


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("I added [B0EAR00001] to your cart.", "I added Voltix Buds Pro to your cart."),
        ("[B0EAR00001] is out of stock.", "Voltix Buds Pro is out of stock."),
        (
            "Options: [B0EAR00001] and (B0HDP00001).",
            "Options: Voltix Buds Pro and (Voltix Over-Ear 700).",
        ),
        # A shortened name isn't the title, so the ID is replaced rather than lost.
        (
            "The Voltix Buds (B0EAR00001) cost $49.99.",
            "The Voltix Buds (Voltix Buds Pro) cost $49.99.",
        ),
        # The title elsewhere in the text doesn't make a lone ID redundant.
        (
            "Voltix Buds Pro is in stock. I reserved [B0EAR00001].",
            "Voltix Buds Pro is in stock. I reserved Voltix Buds Pro.",
        ),
    ],
)
def test_a_bracketed_id_without_its_name_beside_it_becomes_the_title(
    text: str, expected: str
) -> None:
    assert replace_asins(text, TITLES) == expected


def test_an_id_the_catalog_does_not_know_becomes_a_placeholder() -> None:
    assert replace_asins("Try B0NOPE0001 or [B0NOPE0002].", TITLES) == "Try [product] or [product]."


@pytest.mark.parametrize(
    "text",
    [
        "Sony WH-1000XM5, EAN 4006381333931, model SM-G991B.",
        "Not an ASIN: B0EAR0000 (9 characters), XB0EAR00001, b0ear00001.",
        "Call 800-555-0199 or write to support@example.com.",
    ],
)
def test_text_without_an_asin_is_unchanged(text: str) -> None:
    assert replace_asins(text, TITLES) == text
