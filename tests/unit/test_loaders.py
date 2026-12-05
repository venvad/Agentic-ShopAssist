import hashlib
import json
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pytest

from shopassist.ingestion.loaders import (
    PRODUCT_TEXT_LIMIT,
    load_products,
    load_reviews,
    product_hash,
    product_text,
    review_id,
)

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _write(path: Path, rows: list[object]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _product(asin: str = "B0TEST0001", **overrides: object) -> dict[str, object]:
    return {"parent_asin": asin, "title": "Widget", "price": 10.0, **overrides}


def _review(asin: str, user: str, helpful: int = 0, ts: int = 1) -> dict[str, object]:
    return {"parent_asin": asin, "user_id": user, "rating": 5.0, "text": "ok", "timestamp": ts,
            "helpful_vote": helpful}  # fmt: skip


def test_content_hash_is_stable_for_priced_and_unpriced_products() -> None:
    priced = product_hash("Widget", ("a", "b"), "desc", Decimal("10.00"))
    unpriced = product_hash("Widget", ("a", "b"), "desc", None)

    assert priced == product_hash("Widget", ["a", "b"], "desc", Decimal("10.00"))
    assert unpriced == product_hash("Widget", ["a", "b"], "desc", None)
    assert priced != unpriced
    assert len(priced) == 64


def test_content_hash_keeps_field_boundaries() -> None:
    assert product_hash("ab", ("c",), None, None) != product_hash("a", ("bc",), None, None)


def test_equal_prices_hash_the_same_after_rounding_to_cents(tmp_path: Path) -> None:
    path = _write(
        tmp_path / "p.jsonl", [_product("B0TEST0001", price=20), _product("B0TEST0002", price=20.0)]
    )

    products = load_products(path, Counter()).products

    assert products["B0TEST0001"].price == Decimal("20.00")
    assert products["B0TEST0001"].content_hash == products["B0TEST0002"].content_hash


def test_review_id_matches_the_spec_formula() -> None:
    expected = hashlib.sha1(b"B0X|u1|5", usedforsecurity=False).hexdigest()

    assert review_id("B0X", "u1", 5) == expected


@pytest.mark.parametrize(
    ("row", "reason"),
    [
        ({"title": "No ASIN"}, "missing:parent_asin"),
        (_product(title="   "), "string_too_short:title"),
        ({"parent_asin": "B0TEST0001"}, "missing:title"),
        (_product(price=0), "greater_than_equal:price"),
        (_product(price=-5.0), "greater_than_equal:price"),
        (_product(price="12.99"), "float_type:price"),
        (_product(rating_number="many"), "int_type:rating_number"),
        (_product(price=float("inf")), "finite_number:price"),
        (_product(price=float("nan")), "finite_number:price"),
        (_product(price=1e9), "less_than:price"),
        (_product(average_rating=12.0), "less_than_equal:average_rating"),
        (_product(rating_number=-1), "greater_than_equal:rating_number"),
    ],
)
def test_bad_product_rows_are_rejected_with_a_reason(
    tmp_path: Path, row: dict[str, object], reason: str
) -> None:
    rejected: Counter[str] = Counter()

    result = load_products(_write(tmp_path / "p.jsonl", [row]), rejected)

    assert result.products == {}
    assert rejected == {reason: 1}


def test_invalid_json_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "p.jsonl"
    path.write_text("{oops\n\n", encoding="utf-8")
    rejected: Counter[str] = Counter()

    result = load_products(path, rejected)

    assert result.read == 1
    assert rejected == {"json_invalid": 1}


def test_unpriced_products_are_kept(tmp_path: Path) -> None:
    path = _write(tmp_path / "p.jsonl", [_product(price=None)])

    product = load_products(path, Counter()).products["B0TEST0001"]

    assert product.price is None


def test_filtered_load_skips_other_products_without_validating(tmp_path: Path) -> None:
    rows = [_product("B0TEST0001"), _product("B0TEST0002", price=-1.0), _product("B0TEST0003")]
    rejected: Counter[str] = Counter()

    result = load_products(_write(tmp_path / "p.jsonl", rows), rejected, only={"B0TEST0001"})

    assert set(result.products) == {"B0TEST0001"}
    assert result.seen == {"B0TEST0001"}
    assert rejected == {}


def test_filtered_load_matches_asins_with_surrounding_whitespace(tmp_path: Path) -> None:
    rows = [_product(" B0TEST0001 ")]

    result = load_products(_write(tmp_path / "p.jsonl", rows), Counter(), only={"B0TEST0001"})

    assert set(result.products) == {"B0TEST0001"}
    assert result.seen == {"B0TEST0001"}


def test_product_fields_are_mapped(tmp_path: Path) -> None:
    row = _product(
        features=["f1", "f2"],
        description=["line 1", "line 2"],
        main_category="Computers",
        average_rating=4.5,
        rating_number=12,
        images=[{"thumb": "t", "large": None}, {"large": "https://example.com/l.jpg"}],
    )

    product = load_products(_write(tmp_path / "p.jsonl", [row]), Counter()).products["B0TEST0001"]

    assert product.features == ("f1", "f2")
    assert product.description == "line 1\nline 2"
    assert product.category == "Computers"
    assert product.image_url == "https://example.com/l.jpg"
    assert (product.avg_rating, product.rating_count) == (4.5, 12)


def test_product_text_is_truncated(tmp_path: Path) -> None:
    row = _product(features=["x" * 10_000])
    product = load_products(_write(tmp_path / "p.jsonl", [row]), Counter()).products["B0TEST0001"]

    assert len(product_text(product)) == PRODUCT_TEXT_LIMIT
    assert product_text(product).startswith("Widget\n\n")


def test_reviews_keep_the_most_helpful_then_newest_up_to_the_cap(tmp_path: Path) -> None:
    rows = [
        _review("B0A", "u1", helpful=1, ts=1),
        _review("B0A", "u2", helpful=9, ts=1),
        _review("B0A", "u3", helpful=1, ts=5),
        _review("B0A", "u4", helpful=0, ts=9),
    ]

    result = load_reviews(_write(tmp_path / "r.jsonl", rows), 3, Counter())

    kept = result.by_product["B0A"]
    assert [r.helpful_vote for r in kept] == [9, 1, 1]
    assert [r.timestamp for r in kept] == [1, 5, 1]
    assert result.capped == 1


def test_exact_duplicate_reviews_collapse(tmp_path: Path) -> None:
    rows = [_review("B0A", "u1"), _review("B0A", "u1"), _review("B0A", "u2")]

    result = load_reviews(_write(tmp_path / "r.jsonl", rows), 10, Counter())

    assert len(result.by_product["B0A"]) == 2
    assert result.duplicates == 1


@pytest.mark.parametrize(
    ("overrides", "reason"),
    [
        ({"rating": 7.0}, "less_than_equal:rating"),
        ({"rating": float("inf")}, "finite_number:rating"),
        ({"title": " ", "text": ""}, "blank_review"),
    ],
)
def test_out_of_range_and_blank_reviews_are_rejected(
    tmp_path: Path, overrides: dict[str, object], reason: str
) -> None:
    rejected: Counter[str] = Counter()

    load_reviews(_write(tmp_path / "r.jsonl", [{**_review("B0A", "u"), **overrides}]), 10, rejected)

    assert rejected == {reason: 1}


def test_bad_review_rows_are_rejected(tmp_path: Path) -> None:
    rows = [
        {"user_id": "u", "rating": 5.0, "timestamp": 1},
        {**_review("B0A", "u"), "rating": "five"},
    ]
    rejected: Counter[str] = Counter()

    result = load_reviews(_write(tmp_path / "r.jsonl", rows), 10, rejected)

    assert result.by_product == {}
    assert rejected == {"missing:parent_asin": 1, "float_type:rating": 1}


def test_fixture_files_parse_as_documented() -> None:
    rejected_reviews: Counter[str] = Counter()
    reviews = load_reviews(FIXTURES / "reviews.jsonl", 8, rejected_reviews)
    rejected_products: Counter[str] = Counter()
    products = load_products(FIXTURES / "products.jsonl", rejected_products, reviews.by_product)

    assert len(products.products) == 30
    assert sum(p.price is None for p in products.products.values()) == 3
    assert rejected_products == {
        "missing:title": 1,
        "greater_than_equal:price": 1,
        "int_type:rating_number": 1,
        "missing:parent_asin": 1,
        "json_invalid": 1,
    }
    assert set(reviews.by_product) - products.seen == {"B0FIX00099"}
    assert (reviews.duplicates, reviews.capped) == (3, 4)
    assert rejected_reviews == {"missing:parent_asin": 1, "float_type:rating": 1}
