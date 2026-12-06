"""Read and validate the products and reviews JSONL files (spec §6.1).

Bad rows are counted by reason in the result's `rejected` and skipped; they never stop a run.
A reason is `<pydantic error type>:<field>`, for example `missing:title`.
"""

import hashlib
import json
from collections import Counter, defaultdict
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)
from pydantic_core import PydanticCustomError

from shopassist.domain.models import Product

PRODUCT_TEXT_LIMIT = 8000
REVIEW_TEXT_LIMIT = 2000
_CENT = Decimal("0.01")
# numeric(10,2) holds at most 99,999,999.99; anything larger would abort the whole upsert.
_MAX_PRICE = 100_000_000

_NonBlank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class _Image(BaseModel):
    large: str | None = None


class ProductRow(BaseModel):
    # Strict: a field with the wrong type rejects the row instead of being coerced.
    # json.loads accepts Infinity and NaN, which would crash the price conversion.
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    parent_asin: _NonBlank
    title: _NonBlank
    features: list[str] = []
    description: list[str] = []
    # A cent is the smallest price numeric(10,2) can hold; null means "not purchasable".
    price: float | None = Field(default=None, ge=0.01, lt=_MAX_PRICE)
    average_rating: float | None = Field(default=None, ge=0, le=5)  # numeric(3,2)
    rating_number: int | None = Field(default=None, ge=0)
    images: list[_Image] = []
    main_category: str | None = None


class ReviewRow(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    parent_asin: _NonBlank
    user_id: _NonBlank
    rating: float = Field(ge=1, le=5)
    title: str = ""
    text: str = ""
    timestamp: int
    helpful_vote: int = 0

    @model_validator(mode="after")
    def _has_text(self) -> Self:
        # A review with no words would be embedded as blank lines and match nothing useful.
        if not (self.title.strip() or self.text.strip()):
            raise PydanticCustomError("blank_review", "review has no title or text")
        return self


@dataclass(frozen=True, slots=True)
class Review:
    review_id: str
    asin: str  # the product's parent_asin
    rating: float
    title: str
    text: str
    helpful_vote: int
    timestamp: int
    content_hash: str


@dataclass(slots=True)
class ReviewSet:
    by_product: dict[str, list[Review]] = field(default_factory=dict)  # capped, most helpful first
    read: int = 0
    duplicates: int = 0
    capped: int = 0
    rejected: Counter[str] = field(default_factory=Counter)


@dataclass(slots=True)
class ProductSet:
    products: dict[str, Product] = field(default_factory=dict)
    read: int = 0
    matched_asins: set[str] = field(default_factory=set)  # ASINs in include_asins found in file
    rejected: Counter[str] = field(default_factory=Counter)


def product_hash(
    title: str, features: Sequence[str], description: str | None, price: Decimal | None
) -> str:
    """`content_hash` for a product: changes whenever its searchable text or price does."""
    return _sha256(
        title, "; ".join(features), description or "", "" if price is None else str(price)
    )


def review_hash(rating: float, title: str, text: str) -> str:
    return _sha256(str(rating), title, text)


def review_id(parent_asin: str, user_id: str, timestamp: int) -> str:
    return hashlib.sha1(
        f"{parent_asin}|{user_id}|{timestamp}".encode(), usedforsecurity=False
    ).hexdigest()


def product_text(product: Product) -> str:
    """The text that is embedded for a product."""
    features = "; ".join(product.features)
    return f"{product.title}\n\n{features}\n\n{product.description or ''}"[:PRODUCT_TEXT_LIMIT]


def review_text(review: Review) -> str:
    return f"{review.title}\n\n{review.text}"[:REVIEW_TEXT_LIMIT]


def load_reviews(path: Path, max_per_product: int) -> ReviewSet:
    """Load valid reviews grouped by product, keeping `max_per_product` most helpful per product.

    Exact duplicate rows share a review ID, so they collapse into one review.
    """
    result = ReviewSet()
    reviews: defaultdict[str, dict[str, Review]] = defaultdict(dict)
    for line in _lines(path):
        result.read += 1
        try:
            row = ReviewRow.model_validate_json(line)
        except ValidationError as exc:
            result.rejected[_reason(exc)] += 1
            continue
        review = _to_review(row)
        bucket = reviews[review.asin]
        if review.review_id in bucket:
            result.duplicates += 1
        bucket[review.review_id] = review

    for asin, bucket in reviews.items():
        ranked = sorted(bucket.values(), key=lambda r: (r.helpful_vote, r.timestamp), reverse=True)
        result.by_product[asin] = ranked[:max_per_product]
        result.capped += max(0, len(ranked) - max_per_product)
    return result


def load_products(path: Path, include_asins: Collection[str] | None = None) -> ProductSet:
    """Load valid products; with `include_asins`, other ASINs are skipped without validation.

    The products file may hold far more products than the run needs.
    """
    result = ProductSet()
    for line in _lines(path):
        result.read += 1
        try:
            raw = json.loads(line)
        except json.JSONDecodeError:
            result.rejected["json_invalid"] += 1
            continue
        asin = raw.get("parent_asin") if isinstance(raw, dict) else None
        if include_asins is not None and isinstance(asin, str):
            asin = asin.strip()  # validation strips it too
            if asin not in include_asins:
                continue
            result.matched_asins.add(asin)
        try:
            row = ProductRow.model_validate(raw)
        except ValidationError as exc:
            result.rejected[_reason(exc)] += 1
            continue
        result.products[row.parent_asin] = _to_product(row)
    return result


def _lines(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8") as file:
        yield from (line for line in file if line.strip())


def _reason(exc: ValidationError) -> str:
    error = exc.errors()[0]
    location = ".".join(str(part) for part in error["loc"])
    return f"{error['type']}:{location}" if location else error["type"]


def _to_product(row: ProductRow) -> Product:
    price = None if row.price is None else Decimal(str(row.price)).quantize(_CENT)
    description = "\n".join(row.description) or None
    features = tuple(row.features)
    return Product(
        asin=row.parent_asin,
        title=row.title,
        features=features,
        description=description,
        category=row.main_category,
        price=price,
        image_url=next((image.large for image in row.images if image.large), None),
        avg_rating=row.average_rating,
        rating_count=row.rating_number,
        content_hash=product_hash(row.title, features, description, price),
    )


def _to_review(row: ReviewRow) -> Review:
    return Review(
        review_id=review_id(row.parent_asin, row.user_id, row.timestamp),
        asin=row.parent_asin,
        rating=row.rating,
        title=row.title,
        text=row.text,
        helpful_vote=row.helpful_vote,
        timestamp=row.timestamp,
        content_hash=review_hash(row.rating, row.title, row.text),
    )


def _sha256(*parts: str) -> str:
    # A separator that never appears in the text keeps ("ab", "c") and ("a", "bc") apart.
    return hashlib.sha256("\x1f".join(parts).encode()).hexdigest()
