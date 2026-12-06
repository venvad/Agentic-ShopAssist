"""`generate-seed`: draft retrieval rows from the catalog with the seed model (spec §13).

Each query is written from one sampled product, which is labelled the only relevant result
(grade 3). Other products that would also satisfy a query count as misses, so absolute scores
are a lower bound, while comparisons between search modes stay fair. Rows are synthetic and
need human review before they're trusted.
"""

import asyncio
import random

from openai import AsyncOpenAI
from pydantic import BaseModel

from evals.evaluators.retrieval import RetrievalRow
from shopassist.domain.models import Product
from shopassist.infra.repositories.catalog import CatalogRepository

SAMPLE_SEED = 2026
CONCURRENCY = 8
# Rotating styles mixes exact lookups, where BM25 does well, with paraphrases, where dense
# search does, so the eval shows what each half of hybrid search contributes.
QUERY_STYLES = (
    "names the brand and the kind of product",
    "describes the need and one or two distinguishing features, without the brand or model",
    "includes the model number or model name from the title",
)
INSTRUCTIONS = """\
You write test queries for the product search of an online electronics shop with about 1,000
products. Given one product, write one search query that a shopper would type when this exact
product is what they want, so it should be the best match in the catalog. Use 3 to 12 words of
plain shopper language, without quotes, and don't copy the title word for word."""


class _DraftedQuery(BaseModel):
    query: str


async def draft_retrieval_rows(
    catalog: CatalogRepository, client: AsyncOpenAI, model: str, count: int
) -> list[RetrievalRow]:
    """Sample `count` catalog products (the same ones on every run) and write a query for each.

    `model` is a LiteLLM-style name such as `openai/gpt-6-sol`; it's called at high reasoning
    effort, as the spec prescribes for seed data.
    """
    asins = random.Random(SAMPLE_SEED).sample(await catalog.list_asins(), count)  # noqa: S311 - sampling, not security
    products = await catalog.get_many(asins)
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def draft(product: Product, style: str) -> RetrievalRow:
        async with semaphore:
            response = await client.responses.parse(
                model=model.removeprefix("openai/"),  # the OpenAI SDK wants the bare model name
                instructions=INSTRUCTIONS,
                input=_format_prompt(product, style),
                text_format=_DraftedQuery,
                reasoning={"effort": "high"},
            )
        if response.output_parsed is None:
            msg = f"the seed model returned no query for {product.asin}"
            raise ValueError(msg)
        return RetrievalRow(query=response.output_parsed.query, relevant={product.asin: 3})

    return await asyncio.gather(
        *(
            draft(product, QUERY_STYLES[i % len(QUERY_STYLES)])
            for i, product in enumerate(products.values())
        )
    )


def _format_prompt(product: Product, style: str) -> str:
    return (
        f"Title: {product.title}\n"
        f"Category: {product.category or 'unknown'}\n"
        f"Features: {'; '.join(product.features)}\n"
        f"Description: {product.description or ''}\n\n"
        f"Write one query that {style}."
    )
