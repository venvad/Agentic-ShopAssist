from collections import Counter
from decimal import Decimal

from evals.seed import Drafted, document_frequency, draft, leak
from shopassist.domain.models import Product


def _product(asin: str, title: str, features: tuple[str, ...] = ()) -> Product:
    return Product(
        asin=asin,
        title=title,
        features=features,
        description=None,
        category="Headphones",
        price=Decimal("49.99"),
        image_url=None,
        avg_rating=None,
        rating_count=None,
        content_hash="h",
    )


REDTIGER = _product("B0RT", "REDTIGER Wireless Earbuds with Charging Case")
OTHERS = [
    _product(f"B0X{i}", f"Wireless Earbuds Bluetooth model {i}", ("noise cancelling",))
    for i in range(5)
]
DOC_FREQ = document_frequency([REDTIGER, *OTHERS])


def test_a_word_only_a_few_products_have_leaks() -> None:
    reason = leak("redtiger earbuds for running", REDTIGER, DOC_FREQ)

    assert reason == "it uses words that only a few products have: redtiger"


def test_a_query_mostly_copied_from_the_title_leaks() -> None:
    title_heavy = _product("B0T", "Wireless Earbuds Bluetooth Charging")
    doc_freq = Counter({"wireless": 9, "earbuds": 9, "bluetooth": 9, "charging": 9})

    assert leak("wireless bluetooth earbuds", title_heavy, doc_freq) == (
        "most of its words come from the title"
    )


def test_common_words_and_words_no_product_has_do_not_leak() -> None:
    assert leak("noise cancelling earbuds for my commute", OTHERS[0], DOC_FREQ) is None


async def test_a_leaking_draft_is_rewritten_and_one_that_keeps_leaking_is_dropped() -> None:
    prompts: list[str] = []
    replies = iter(["redtiger earbuds", "earbuds that stay put on a run"])

    async def write(prompt: str) -> str:
        prompts.append(prompt)
        return next(replies)

    async def stubborn(prompt: str) -> str:
        return "redtiger earbuds"

    products = {REDTIGER.asin: REDTIGER}
    styles = {"need": "describes the need"}

    kept = await draft(products, write, styles, DOC_FREQ)
    dropped = await draft(products, stubborn, styles, DOC_FREQ)

    assert kept == [Drafted("B0RT", "earbuds that stay put on a run", "need")]
    assert "gives the product away: it uses words that only a few products have" in prompts[1]
    assert dropped == [None]


async def test_exempt_styles_and_unchecked_runs_keep_every_draft() -> None:
    async def write(prompt: str) -> str:
        return "redtiger earbuds"

    products = {REDTIGER.asin: REDTIGER}

    exempt = await draft(products, write, {"model": "names the model"}, DOC_FREQ, {"model"})
    unchecked = await draft(products, write, {"spec": "asks about a spec"})

    assert exempt == [Drafted("B0RT", "redtiger earbuds", "model")]
    assert unchecked == [Drafted("B0RT", "redtiger earbuds", "spec")]
