"""The last node of every turn: product IDs in the answer become product names (spec §10.7).

The coordinator sees ASINs everywhere (the products shown so far, search results, its own
delegations) and is told to name products by title. This catches the times it doesn't. ASINs
aren't secret (product cards carry them); an answer that reads "add B0EAR00001?" is just bad.
"""

import re
from collections.abc import Mapping

from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableConfig

from shopassist.agents.context import RequestContext
from shopassist.agents.coordinator import FALLBACK_ANSWER
from shopassist.agents.state import ParentState

ASIN_SHAPE = r"B0[A-Z0-9]{8}"  # every product in the catalog has this shape
ASIN = re.compile(rf"\b{ASIN_SHAPE}\b")
# An ID in brackets, as the search results print it ("[B0EAR00001] Voltix Buds Pro"), or in
# parentheses, as after a name ("Voltix Buds Pro (B0EAR00001)").
BRACKETED_ASIN = re.compile(
    rf"\[(?P<square>{ASIN_SHAPE})\](?P<after>[ \t]?)"
    rf"|(?P<before>[ \t]?)\((?:ASIN:?[ \t]*)?(?P<round>{ASIN_SHAPE})\)"
)
UNKNOWN_PRODUCT = "[product]"


async def output_guard(state: ParentState, config: RunnableConfig) -> dict[str, object]:
    """Store the turn's answer, with its product IDs replaced, as the next assistant message.

    The only node that writes the answer the shopper sees and the conversation keeps.
    """
    answer = state.turn.answer or FALLBACK_ANSWER
    if asins := sorted(set(ASIN.findall(answer))):
        products = await RequestContext.from_config(config).catalog.get_many(asins)
        answer = replace_asins(answer, {asin: p.title for asin, p in products.items()})
    return {
        "turn": state.turn.model_copy(update={"answer": answer}),
        "messages": [AIMessage(answer)],
    }


def replace_asins(text: str, titles: Mapping[str, str]) -> str:
    """Replace product IDs with product titles.

    An ID in brackets right before its product's title, or in parentheses right after it, is
    dropped: the name is already there. Any other ID becomes its title, and one missing from
    `titles` (made up) becomes `[product]`.
    """

    def bracketed(match: re.Match[str]) -> str:
        if asin := match["square"]:
            title = titles.get(asin, UNKNOWN_PRODUCT)
            if match.string[match.end() :].lower().startswith(title.lower()):
                return ""
            return title + match["after"]
        title = titles.get(match["round"], UNKNOWN_PRODUCT)
        if match.string[: match.start()].lower().endswith(title.lower()):
            return ""
        return f"{match['before']}({title})"

    text = BRACKETED_ASIN.sub(bracketed, text)
    return ASIN.sub(lambda match: titles.get(match.group(), UNKNOWN_PRODUCT), text)
