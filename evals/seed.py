"""`generate-seed`: draft eval rows from the catalog with the seed model (spec §13).

Each row is written from one sampled product:
- a retrieval query, which labels that product the only relevant result (grade 3). Other
  products that would also satisfy the query count as misses, so absolute scores are a lower
  bound, while comparisons between search modes stay fair;
- a generation question, whose answer should show that product.

Retrieval drafts that give their product away (see `leak`) are sent back for a rewrite, and
dropped if they still do. Rows are synthetic and need human review before they're trusted.
"""

import asyncio
import random
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterable, Mapping
from dataclasses import dataclass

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
# search does, so the eval shows what each half of hybrid search contributes. Rows record
# their style, so each can be scored on its own.
QUERY_STYLES = {
    "brand": "names the brand and the kind of product",
    "need": (
        "describes the need and one or two distinguishing features, without the brand or model"
    ),
    "model": "includes the model number or model name from the title",
}
# A model-number query is meant to pick out one product, so the leak check would only reject it.
LEAK_EXEMPT_STYLES = {"model"}
# Spec questions are answered from the catalog, the others mostly from reviews.
QUESTION_STYLES = {
    "spec": "asks about one specific spec or feature",
    "reviews": (
        "asks what buyers say about one aspect, such as comfort, battery life or build quality"
    ),
    "use": "asks whether it suits a particular use",
}
# The first version asked for a query that made this product "the best match in the catalog",
# and the model met that by copying the title's rarest word; other matches are fine now.
RETRIEVAL_INSTRUCTIONS = """\
You write test queries for the product search of an online electronics shop with about 1,000
products. Given one product, write one search query that a shopper who wants this kind of
product would type. Other products may match it too. Use 3 to 12 words of plain shopper
language, without quotes, and don't copy the title word for word."""
GENERATION_INSTRUCTIONS = """\
You write test questions for the chat assistant of an online electronics shop with about 1,000
products. Given one product, write one question a shopper would ask the assistant about it, in
one sentence of plain shopper language. Name the product the way a shopper would (the brand and
the kind of product, or the model), so the assistant can find it, without copying the title
word for word. The question must be answerable from the product's details or its reviews."""

# A word found in this many products or fewer all but names the product on its own (the
# 2026-12-08 audit: half the first retrieval set had a word found in one product only).
RARE_WORD_MAX_PRODUCTS = 3
MAX_TITLE_SHARE = 0.5  # the share of a query's words that may come from its product's title
LEAK_REWRITES = 2  # how often a leaking draft is sent back before it's dropped
_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    "a an and are as at be best but by for from good i in is it me my of on or that the this "  # noqa: SIM905
    "to under up with you your".split()
)


type Writer = Callable[[str], Awaitable[str]]  # a prompt in, the seed model's draft out


class _Draft(BaseModel):
    text: str


@dataclass(frozen=True, slots=True)
class Drafted:
    asin: str
    text: str
    style: str


def words(text: str) -> set[str]:
    """Lowercase words and numbers, without stopwords."""
    return set(_WORD.findall(text.lower())) - _STOPWORDS


def product_words(product: Product) -> set[str]:
    return words(" ".join([product.title, *product.features, product.description or ""]))


def document_frequency(products: Iterable[Product]) -> Counter[str]:
    """How many products each word appears in."""
    counts: Counter[str] = Counter()
    for product in products:
        counts.update(product_words(product))
    return counts


def leak(text: str, product: Product, doc_freq: Mapping[str, int]) -> str | None:
    """Why `text` gives `product` away, or None.

    It does when it contains a word that only a few products have (a rare brand or model
    code), or when most of its words come from the product's title. A word no product has
    (a typo, a shopper's own word) can't give anything away.
    """
    query = words(text)
    rare = sorted(w for w in query if 0 < doc_freq.get(w, 0) <= RARE_WORD_MAX_PRODUCTS)
    if rare:
        return f"it uses words that only a few products have: {', '.join(rare)}"
    if query and len(query & words(product.title)) / len(query) > MAX_TITLE_SHARE:
        return "most of its words come from the title"
    return None


async def draft_retrieval_rows(
    catalog: CatalogRepository, client: AsyncOpenAI, model: str, count: int
) -> tuple[list[RetrievalRow], int]:
    """A search query for each of `count` sampled products (the same ones every run), and how
    many products were dropped because every draft leaked.
    """
    asins = await _sample(catalog, count, RETRIEVAL_SAMPLE_SEED)
    every_product = await catalog.get_many(await catalog.list_asins())
    drafts = await draft(
        await catalog.get_many(asins),
        _openai_writer(client, model, RETRIEVAL_INSTRUCTIONS),
        QUERY_STYLES,
        document_frequency(every_product.values()),
        LEAK_EXEMPT_STYLES,
    )
    rows = [RetrievalRow(query=d.text, relevant={d.asin: 3}, style=d.style) for d in drafts if d]
    return rows, len(drafts) - len(rows)


async def draft_generation_rows(
    catalog: CatalogRepository, client: AsyncOpenAI, model: str, count: int
) -> list[GenerationRow]:
    """Write a shopper's question for each of `count` sampled products (the same every run)."""
    asins = await _sample(catalog, count, GENERATION_SAMPLE_SEED)
    drafts = await draft(
        await catalog.get_many(asins),
        _openai_writer(client, model, GENERATION_INSTRUCTIONS),
        QUESTION_STYLES,
    )
    return [GenerationRow(question=d.text, reference_asins=[d.asin]) for d in drafts if d]


async def _sample(catalog: CatalogRepository, count: int, seed: int) -> list[str]:
    return random.Random(seed).sample(await catalog.list_asins(), count)  # noqa: S311 - sampling, not security


async def draft(
    products: Mapping[str, Product],
    write: Writer,
    styles: Mapping[str, str],
    doc_freq: Mapping[str, int] | None = None,
    leak_exempt: Collection[str] = (),
) -> list[Drafted | None]:
    """One draft per product, rotating through `styles`, or None for a product whose drafts
    all leaked.

    With `doc_freq`, a draft that leaks (`leak`) goes back to the writer with the reason, up to
    `LEAK_REWRITES` times, unless its style is in `leak_exempt`.
    """
    semaphore = asyncio.Semaphore(CONCURRENCY)
    names = list(styles)

    async def one(product: Product, style: str) -> Drafted | None:
        prompt = _format_prompt(product, styles[style])
        async with semaphore:
            text = await write(prompt)
            if doc_freq is None or style in leak_exempt:
                return Drafted(product.asin, text, style)
            for _ in range(LEAK_REWRITES):
                reason = leak(text, product, doc_freq)
                if reason is None:
                    return Drafted(product.asin, text, style)
                text = await write(
                    f"{prompt}\n\nYour draft {text!r} gives the product away: {reason}. "
                    "Write a different one."
                )
        return None if leak(text, product, doc_freq) else Drafted(product.asin, text, style)

    return await asyncio.gather(
        *(one(product, names[i % len(names)]) for i, product in enumerate(products.values()))
    )


def _openai_writer(client: AsyncOpenAI, model: str, instructions: str) -> Writer:
    """Calls `model`, a LiteLLM-style name such as `openai/gpt-6-sol`, at high reasoning effort,
    as the spec prescribes for seed data.
    """

    async def write(prompt: str) -> str:
        response = await client.responses.parse(
            model=model.removeprefix("openai/"),  # the OpenAI SDK wants the bare model name
            instructions=instructions,
            input=prompt,
            text_format=_Draft,
            reasoning={"effort": "high"},
        )
        if response.output_parsed is None:
            msg = "the seed model returned nothing"
            raise ValueError(msg)
        return response.output_parsed.text

    return write


def _format_prompt(product: Product, style: str) -> str:
    return (
        f"Title: {product.title}\n"
        f"Category: {product.category or 'unknown'}\n"
        f"Features: {'; '.join(product.features)}\n"
        f"Description: {product.description or ''}\n\n"
        f"Write one that {style}."
    )
