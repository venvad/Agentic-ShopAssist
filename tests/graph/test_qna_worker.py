"""The qna worker subgraph, end to end with a scripted model and an in-memory catalog."""

from typing import Any

from langchain_core.messages import AIMessage, ToolMessage

from shopassist.agents.context import RequestContext
from shopassist.agents.specs import SPECS
from shopassist.agents.state import WorkerResult
from shopassist.agents.worker import build_worker
from shopassist.domain.models import ReviewSnippet
from shopassist.llm.gateway import LLMGateway
from shopassist.retrieval.rerank import NoopReranker
from shopassist.services.catalog_service import CatalogService
from tests.fakes.llm import ScriptedChatModel, tool_call, tool_call_reply
from tests.fakes.ports import FakeCatalog, FakeIndex, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")
HEADPHONES = make_product("B0HDP00001", "Voltix Over-Ear 700", "129.00")
REVIEW = ReviewSnippet("B0EAR00001", 5.0, "Battery easily lasts a week of commuting.")
QNA = SPECS["qna"]


def _context(asins: list[str]) -> RequestContext:
    index = FakeIndex(asins, reviews=[REVIEW])
    catalog = CatalogService(index, FakeCatalog([EARBUDS, HEADPHONES]), NoopReranker())
    return RequestContext(catalog=catalog)


async def _run(
    replies: list[AIMessage], asins: list[str] | None = None
) -> tuple[dict[str, Any], ScriptedChatModel]:
    model = ScriptedChatModel(replies=replies)
    worker = build_worker(QNA, LLMGateway({QNA.model_group: model}))
    context = _context(asins if asins is not None else [EARBUDS.asin, HEADPHONES.asin])
    state = await worker.ainvoke({"task": "Find wireless earbuds"}, context.to_config())
    assert model.replies == [], "every scripted reply should have been used"
    return state, model


def _report(status: str, summary: str, references: list[str]) -> AIMessage:
    args = {"status": status, "summary": summary, "references": references}
    return tool_call_reply(tool_call("WorkerResult", "result", **args))


async def test_reported_references_are_limited_to_retrieved_products_once_each() -> None:
    state, model = await _run(
        [
            tool_call_reply(tool_call("search_products", "c1", query="wireless earbuds")),
            _report("done", "Voltix Buds Pro, $49.99", [EARBUDS.asin, "B0MADEUP01", EARBUDS.asin]),
        ]
    )

    assert state["result"] == WorkerResult(
        status="done", summary="Voltix Buds Pro, $49.99", references=[EARBUDS.asin]
    )
    assert state["retrieved_asins"] == [EARBUDS.asin, HEADPHONES.asin]
    # The second call sees the search results, with ASINs the model can act on.
    observation = model.sent[1][-1]
    assert isinstance(observation, ToolMessage)
    assert observation.content.startswith(f"[{EARBUDS.asin}] Voltix Buds Pro | $49.99")


async def test_done_without_valid_references_cites_the_retrieved_products() -> None:
    state, _ = await _run(
        [
            tool_call_reply(tool_call("search_products", "c1", query="earbuds")),
            _report("done", "Two options found.", ["B0MADEUP01"]),
        ]
    )

    assert state["result"].references == [EARBUDS.asin, HEADPHONES.asin]


async def test_needs_user_input_keeps_no_fallback_references() -> None:
    state, _ = await _run([_report("needs_user_input", "Which budget?", [])])

    assert state["result"] == WorkerResult(
        status="needs_user_input", summary="Which budget?", references=[]
    )


async def test_plain_text_reply_finishes_with_the_retrieved_products() -> None:
    state, _ = await _run(
        [
            tool_call_reply(tool_call("search_products", "c1", query="earbuds")),
            AIMessage(content="The Voltix Buds Pro cost $49.99."),
        ]
    )

    assert state["result"] == WorkerResult(
        status="done",
        summary="The Voltix Buds Pro cost $49.99.",
        references=[EARBUDS.asin, HEADPHONES.asin],
    )


async def test_parallel_calls_all_run_and_their_asins_merge_in_order() -> None:
    state, model = await _run(
        [
            tool_call_reply(
                tool_call("search_reviews", "c1", query="battery", asins=[EARBUDS.asin]),
                tool_call("search_products", "c2", query="headphones"),
            ),
            _report("done", "Summary", [HEADPHONES.asin, EARBUDS.asin]),
        ]
    )

    observations = model.sent[1][-2:]
    assert [m.tool_call_id for m in observations if isinstance(m, ToolMessage)] == ["c1", "c2"]
    assert state["retrieved_asins"] == [EARBUDS.asin, HEADPHONES.asin]
    assert state["result"].references == [HEADPHONES.asin, EARBUDS.asin]


async def test_step_cap_forces_result_with_only_worker_result_bound() -> None:
    searches = [
        tool_call_reply(tool_call("search_products", f"c{i}", query=f"earbuds {i}"))
        for i in range(QNA.max_steps)
    ]
    state, model = await _run([*searches, AIMessage(content="Best I found: Voltix Buds Pro.")])

    assert len(model.sent) == QNA.max_steps + 1
    assert model.bound_tools[0] == ["search_products", "search_reviews", "WorkerResult"]
    assert model.bound_tools[-1] == ["WorkerResult"]
    assert state["result"].summary == "Best I found: Voltix Buds Pro."


async def test_bad_tool_calls_become_observations_and_the_worker_recovers() -> None:
    state, model = await _run(
        [
            tool_call_reply(
                tool_call("search_products", "c1", query="earbuds", top_k=50),
                tool_call("check_warranty", "c2", asin=EARBUDS.asin),
            ),
            tool_call_reply(tool_call("search_products", "c3", query="earbuds", top_k=5)),
            _report("done", "Voltix Buds Pro", [EARBUDS.asin]),
        ]
    )

    bad_args, unknown_tool = model.sent[1][-2:]
    assert (
        bad_args.content
        == "ERROR[invalid_arguments]: top_k: Input should be less than or equal to 10"
    )
    assert unknown_tool.content == "ERROR[unknown_tool]: there is no tool named 'check_warranty'"
    assert state["result"].references == [EARBUDS.asin]


async def test_provider_refusal_fails_the_task_as_declined() -> None:
    refusal = AIMessage(content="", response_metadata={"finish_reason": "content_filter"})

    state, _ = await _run([refusal])

    assert state["result"] == WorkerResult(status="failed", summary="declined", references=[])


async def test_malformed_worker_result_keeps_summary_and_valid_references() -> None:
    # As from a real model: the tool call carries the answer and the message has no text.
    malformed = _report("finished", "Voltix Buds Pro, $49.99.", [EARBUDS.asin])

    state, _ = await _run(
        [tool_call_reply(tool_call("search_products", "c1", query="buds")), malformed]
    )

    assert state["result"] == WorkerResult(
        status="done",
        summary="Voltix Buds Pro, $49.99.",
        references=[EARBUDS.asin],
    )


async def test_malformed_worker_result_preserves_needs_user_input_status() -> None:
    malformed = tool_call_reply(
        tool_call(
            "WorkerResult",
            "result",
            status="needs_user_input",
            summary="Which size?",
            references=None,
        )
    )

    state, _ = await _run([malformed])

    assert state["result"] == WorkerResult(
        status="needs_user_input", summary="Which size?", references=[]
    )


async def test_empty_reply_fails_task() -> None:
    state, _ = await _run([AIMessage(content="")])

    assert state["result"] == WorkerResult(
        status="failed", summary="The worker gave no answer.", references=[]
    )
