"""Product and review search tools (spec §10.5). Docstrings and field descriptions are prompts."""

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from shopassist.agents.context import RequestContext
from shopassist.agents.tools.registry import ToolArtifact
from shopassist.domain.models import Product, ReviewSnippet

SNIPPET_CHARS = 200
REVIEW_CHARS = 300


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


@tool(args_schema=SearchProductsArgs, response_format="content_and_artifact")
async def search_products(
    query: str, config: RunnableConfig, top_k: int = 5, max_price: float | None = None
) -> tuple[str, ToolArtifact]:
    """Search the electronics catalog. Returns one line per product, best match first.

    For a request about several different items, call this once per item, with 1-5 short
    queries in parallel in the same turn. Don't repeat a search whose results you already
    have. Without a brand, search broadly (the product type and key features).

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


def format_product(product: Product) -> str:
    """`[asin] title | $price | ★rating (count)`, then a snippet of what the product is."""
    price = f"${product.price:.2f}" if product.price is not None else "price unavailable"
    rating = (
        f"★{product.avg_rating} ({product.rating_count or 0})"
        if product.avg_rating is not None
        else "no ratings"
    )
    # Many products have no description; their feature list says what they are instead.
    about = product.description or "; ".join(product.features)
    header = f"[{product.asin}] {product.title} | {price} | {rating}"
    return f"{header}\n  {_one_line(about)[:SNIPPET_CHARS]}" if about else header


def format_review(review: ReviewSnippet) -> str:
    return f"[{review.asin}] ★{review.rating:g}: {_one_line(review.text)[:REVIEW_CHARS]}"


def _one_line(text: str) -> str:
    """Collapse newlines and runs of spaces, so each result stays on its own lines."""
    return " ".join(text.split())
