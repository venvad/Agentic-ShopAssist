"""Product and review search, and full listings by ASIN.

Docstrings and field descriptions are prompts.
"""

import re
from collections.abc import Collection, Sequence

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from shopassist.agents.context import RequestContext
from shopassist.agents.tools.registry import ToolArtifact
from shopassist.domain.models import Product, ReviewSnippet

SNIPPET_CHARS = 200
# The whole text of 93% of reviews (the median is 116 characters); 300 cut one in five.
REVIEW_CHARS = 600
# A whole listing in 4 of 5 products; past it is mostly the tail of a long description.
DETAIL_CHARS = 2000
# Ends a listing that was cut, so the model doesn't take a detail past the cut for a missing one.
CUT_MARK = " … (listing cut here)"
REVIEW_CUT_MARK = " … (review cut here)"
_ENTRY_START = re.compile(r"\n(?=\[)")  # each product or review line begins with `[asin]`


class SearchProductsArgs(BaseModel):
    query: str = Field(min_length=1, description="A short search, e.g. 'wireless earbuds'.")
    top_k: int = Field(default=5, ge=1, le=10, description="How many products to return.")
    max_price: float | None = Field(
        default=None, gt=0, description="Only products costing at most this many US dollars."
    )


class SearchReviewsArgs(BaseModel):
    query: str = Field(min_length=1, description="What to look for, e.g. 'battery life'.")
    asins: list[str] = Field(
        min_length=1, max_length=10, description="ASINs of the products whose reviews to search."
    )
    top_k: int = Field(default=5, ge=1, le=10, description="How many reviews to return.")


class ProductDetailsArgs(BaseModel):
    asins: list[str] = Field(
        min_length=1, max_length=3, description="ASINs of the products to read in full."
    )


@tool(args_schema=SearchProductsArgs, response_format="content_and_artifact")
async def search_products(
    query: str, config: RunnableConfig, top_k: int = 5, max_price: float | None = None
) -> tuple[str, ToolArtifact]:
    """Search the electronics catalog. Returns one line per product, best match first.

    For a request about several different items, call this once per item, with 1-3 short
    queries in parallel in the same turn. You can search at most 3 times per task. Don't
    repeat a search whose results you already have. Without a brand, search broadly (the
    product type and key features).

    Example: search_products(query="noise cancelling headphones", max_price=150)
    """
    products = await RequestContext.from_config(config).catalog.search_products(
        query, top_k, max_price
    )
    text = "\n".join(format_product(p) for p in products) or "No products found."
    return text, {"asins": [p.asin for p in products]}


@tool(args_schema=SearchReviewsArgs, response_format="content_and_artifact")
async def search_reviews(
    query: str, asins: list[str], config: RunnableConfig, top_k: int = 5
) -> tuple[str, ToolArtifact]:
    """Search customer reviews of specific products, for questions about opinions and experience.

    Get the ASINs from search_products first, unless the task already names them.

    Example: search_reviews(query="battery life", asins=["B0EXAMPLE1"])
    """
    reviews = await RequestContext.from_config(config).catalog.search_reviews(query, asins, top_k)
    text = "\n".join(format_review(r) for r in reviews) or "No matching reviews."
    return text, {"asins": list(dict.fromkeys(r.asin for r in reviews))}


@tool(args_schema=ProductDetailsArgs, response_format="content_and_artifact")
async def get_product_details(asins: list[str], config: RunnableConfig) -> tuple[str, ToolArtifact]:
    """Read products' full listings: every feature and the description.

    search_products shows only the start of each listing. Before saying a listing doesn't give
    a detail (a spec, a feature, what's in the box, what it works with), read it here. A very
    long listing ends with "(listing cut here)": if the detail isn't in the part shown, say
    that part doesn't mention it, not that the listing lacks it.

    Example: get_product_details(asins=["B0EXAMPLE1"])
    """
    products = await RequestContext.from_config(config).catalog.get_many(asins)
    lines = [
        format_details(products[asin]) if asin in products else f"[{asin}] not in the catalog"
        for asin in asins
    ]
    return "\n".join(lines), {"asins": [asin for asin in asins if asin in products]}


def format_details(product: Product) -> str:
    """`format_product`'s first line, then the features and description; a listing longer than
    `DETAIL_CHARS` is cut there and ends with `CUT_MARK`.
    """
    features = "; ".join(_one_line(f) for f in product.features) or "none listed"
    listing = f"Features: {features} | Description: {_one_line(product.description or 'none')}"
    if len(listing) > DETAIL_CHARS:
        listing = listing[:DETAIL_CHARS] + CUT_MARK
    return f"{_header(product)}\n  {listing}"


def format_product(product: Product) -> str:
    """`[asin] title | $price | ★rating (count)`, then a snippet of what the product is."""
    # Many products have no description; their feature list says what they are instead.
    about = product.description or "; ".join(product.features)
    header = _header(product)
    return f"{header}\n  {_one_line(about)[:SNIPPET_CHARS]}" if about else header


def format_review(review: ReviewSnippet) -> str:
    """`[asin] ★rating "title": text`; a text longer than `REVIEW_CHARS` is cut there and ends
    with `REVIEW_CUT_MARK`.
    """
    # Shoppers often put the verdict in the title ("Headband cracked in 3 weeks").
    title = f' "{_one_line(review.title)}"' if review.title.strip() else ""
    text = _one_line(review.text)
    if len(text) > REVIEW_CHARS:
        text = text[:REVIEW_CHARS] + REVIEW_CUT_MARK
    return f"[{review.asin}] ★{review.rating:g}{title}: {text}"


def entries_about(outputs: Sequence[str], asins: Collection[str]) -> list[str]:
    """The products and reviews in search tool outputs that are about `asins`, each once.

    Reads what `format_product`, `format_details` and `format_review` write: an entry starts
    with `[asin]`, and a product's indented description or listing line belongs to it.
    """
    entries = (entry for output in outputs for entry in _ENTRY_START.split(output))
    return list(
        dict.fromkeys(e for e in entries if e.startswith("[") and e[1 : e.find("]")] in asins)
    )


def _header(product: Product) -> str:
    price = f"${product.price:.2f}" if product.price is not None else "price unavailable"
    rating = (
        f"★{product.avg_rating} ({product.rating_count or 0})"
        if product.avg_rating is not None
        else "no ratings"
    )
    return f"[{product.asin}] {_one_line(product.title)} | {price} | {rating}"


def _one_line(text: str) -> str:
    """Collapse newlines and runs of spaces, so each result stays on its own lines."""
    return " ".join(text.split())
