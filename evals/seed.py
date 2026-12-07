"""`generate-seed`: draft eval rows from the catalog with the seed model (spec §13).

Each row is written from one sampled product:
- a retrieval query, which labels that product the only relevant result (grade 3). Other
  products that would also satisfy the query count as misses, so absolute scores are a lower
  bound, while comparisons between search modes stay fair;
- a generation question, whose answer should show that product.

Rows are synthetic and need human review before they're trusted.
"""

import asyncio
import random
from collections.abc import Sequence

from openai import AsyncOpenAI
from pydantic import BaseModel

from evals.evaluators.generation import GenerationRow
from evals.evaluators.retrieval import RetrievalRow
from shopassist.domain.models import Product
from shopassist.infra.repositories.catalog import CatalogRepository

RETRIEVAL_SAMPLE_SEED = 2026
GENERATION_SAMPLE_SEED = 2027  # a different sample, so the two sets cover more of the catalog
CONCURRENCY = 8
# Rotating styles mixes exact lookups, where BM25 does well, with paraphrases, where dense
# search does, so the eval shows what each half of hybrid search contributes.
QUERY_STYLES = (
    "names the brand and the kind of product",
    "describes the need and one or two distinguishing features, without the brand or model",
    "includes the model number or model name from the title",
)
# Spec questions are answered from the catalog, the others mostly from reviews.
QUESTION_STYLES = (
    "asks about one specific spec or feature",
    "asks what buyers say about one aspect, such as comfort, battery life or build quality",
    "asks whether it suits a particular use",
)
RETRIEVAL_INSTRUCTIONS = """\
You write test queries for the product search of an online electronics shop with about 1,000
products. Given one product, write one search query that a shopper would type when this exact
product is what they want, so it should be the best match in the catalog. Use 3 to 12 words of
plain shopper language, without quotes, and don't copy the title word for word."""
GENERATION_INSTRUCTIONS = """\
You write test questions for the chat assistant of an online electronics shop with about 1,000
products. Given one product, write one question a shopper would ask the assistant about it, in
one sentence of plain shopper language. Name the product the way a shopper would (the brand and
the kind of product, or the model), so the assistant can find it, without copying the title
word for word. The question must be answerable from the product's details or its reviews."""


class _Draft(BaseModel):
    text: str


async def draft_retrieval_rows(
    catalog: CatalogRepository, client: AsyncOpenAI, model: str, count: int
) -> list[RetrievalRow]:
    """Write a search query for each of `count` sampled products (the same ones every run)."""
    asins = await _sample(catalog, count, RETRIEVAL_SAMPLE_SEED)
    drafts = await _draft(catalog, client, model, asins, RETRIEVAL_INSTRUCTIONS, QUERY_STYLES)
    return [RetrievalRow(query=text, relevant={asin: 3}) for asin, text in drafts]


async def draft_generation_rows(
    catalog: CatalogRepository, client: AsyncOpenAI, model: str, count: int
) -> list[GenerationRow]:
    """Write a shopper's question for each of `count` sampled products (the same every run)."""
    asins = await _sample(catalog, count, GENERATION_SAMPLE_SEED)
    drafts = await _draft(catalog, client, model, asins, GENERATION_INSTRUCTIONS, QUESTION_STYLES)
    return [GenerationRow(question=text, reference_asins=[asin]) for asin, text in drafts]


async def _sample(catalog: CatalogRepository, count: int, seed: int) -> list[str]:
    return random.Random(seed).sample(await catalog.list_asins(), count)  # noqa: S311 - sampling, not security


async def _draft(
    catalog: CatalogRepository,
    client: AsyncOpenAI,
    model: str,
    asins: Sequence[str],
    instructions: str,
    styles: Sequence[str],
) -> list[tuple[str, str]]:
    """One `(asin, text)` per product, rotating through `styles`.

    `model` is a LiteLLM-style name such as `openai/gpt-6-sol`; it's called at high reasoning
    effort, as the spec prescribes for seed data.
    """
    products = await catalog.get_many(asins)
    semaphore = asyncio.Semaphore(CONCURRENCY)

    async def draft(product: Product, style: str) -> tuple[str, str]:
        async with semaphore:
            response = await client.responses.parse(
                model=model.removeprefix("openai/"),  # the OpenAI SDK wants the bare model name
                instructions=instructions,
                input=_format_prompt(product, style),
                text_format=_Draft,
                reasoning={"effort": "high"},
            )
        if response.output_parsed is None:
            msg = f"the seed model returned nothing for {product.asin}"
            raise ValueError(msg)
        return product.asin, response.output_parsed.text

    return await asyncio.gather(
        *(draft(product, styles[i % len(styles)]) for i, product in enumerate(products.values()))
    )


def _format_prompt(product: Product, style: str) -> str:
    return (
        f"Title: {product.title}\n"
        f"Category: {product.category or 'unknown'}\n"
        f"Features: {'; '.join(product.features)}\n"
        f"Description: {product.description or ''}\n\n"
        f"Write one that {style}."
    )
