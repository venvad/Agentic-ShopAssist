from collections.abc import Sequence
from uuid import uuid4

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from evals.cli import DATASET_FILES
from evals.evaluators.generation import (
    GenerationRow,
    RowResult,
    format_report,
    load_rows,
    metrics,
    run_row,
    scores,
)
from evals.judge import Claim
from shopassist.agents.context import RequestContext
from shopassist.agents.graph import build_graph, checkpoint_serializer
from shopassist.config import AgentSettings
from shopassist.llm.gateway import LLMGateway
from tests.fakes.context import fake_context
from tests.fakes.llm import (
    ScriptedChatModel,
    delegate_reply,
    report_reply,
    tool_call,
    tool_call_reply,
)
from tests.fakes.ports import FakeCatalog, FakeIndex, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")
ROW = GenerationRow(question="Any good wireless earbuds?", reference_asins=[EARBUDS.asin])


async def test_run_row_has_the_judge_check_the_answer_against_the_raw_search_results() -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("qna", "Find wireless earbuds"), AIMessage("They cost $49.99.")]
    )
    search = tool_call_reply(tool_call("search_products", "s1", query="wireless earbuds"))
    workers = ScriptedChatModel(replies=[search, report_reply("done", "Buds", [EARBUDS.asin])])
    gateway = LLMGateway({"router-fast": coordinator, "agent-default": workers})
    graph = build_graph(gateway, AgentSettings(), InMemorySaver(serde=checkpoint_serializer()))
    checked: list[tuple[str, Sequence[str], str]] = []

    def new_context() -> RequestContext:
        index = FakeIndex([EARBUDS.asin])
        return fake_context(index, FakeCatalog([EARBUDS]), thread_id=str(uuid4()))

    async def check_claims(question: str, contexts: Sequence[str], answer: str) -> list[Claim]:
        checked.append((question, contexts, answer))
        return [Claim(claim="They cost $49.99", supported=True)]

    result = await run_row(graph, new_context, check_claims, ROW)

    assert (result.answer, result.references) == ("They cost $49.99.", [EARBUDS.asin])
    [(question, contexts, answer)] = checked
    assert (question, answer) == (ROW.question, "They cost $49.99.")
    assert contexts[0].startswith("[B0EAR00001] Voltix Buds Pro")
    assert scores(result) == {"reference_hit": 1.0, "faithfulness": 1.0}


def test_faithfulness_skips_answers_without_claims_and_the_report_lists_failures() -> None:
    other = GenerationRow(question="Hello?", reference_asins=["B0OTHER001"])
    half = RowResult(
        ROW,
        "They cost $49.99 and float.",
        [EARBUDS.asin],
        [Claim(claim="cost $49.99", supported=True), Claim(claim="they float", supported=False)],
    )
    no_claims = RowResult(other, "Hi! What are you shopping for?", [], [])

    assert (half.faithfulness, no_claims.faithfulness) == (0.5, None)
    assert scores(no_claims) == {"reference_hit": 0.0}
    assert metrics([half, no_claims]) == {"reference_hit": 0.5, "faithfulness": 0.5}
    report = format_report([half, no_claims])
    assert "faithfulness: 0.500 (1 rows with claims)" in report
    assert "- Hello?\n  expected ['B0OTHER001'], shown []" in report
    assert "- Any good wireless earbuds?\n  they float" in report


def test_dataset_rows_load() -> None:
    assert len(load_rows(DATASET_FILES["generation"])) >= 30
