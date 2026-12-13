from collections.abc import Sequence
from uuid import uuid4

from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from evals.datasets import DATASET_FILES, load_rows
from evals.evaluators.generation import (
    SLICES,
    GenerationRow,
    RowResult,
    format_report,
    metrics,
    run_row,
    scores,
    verdict_records,
)
from evals.judge import Claim
from shopassist.agents.context import RequestContext
from shopassist.agents.graph import build_graph, checkpoint_serializer
from shopassist.config import AgentSettings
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
ROW = GenerationRow(
    slice="fact",
    question="How long does its battery last?",
    context_asins=[EARBUDS.asin],
    rubric="Says the battery lasts 30 hours.",
)
MISSING = GenerationRow(
    slice="missing_spec",
    question="Is it waterproof?",
    context_asins=[EARBUDS.asin],
    rubric="Says the listing doesn't say, without guessing.",
)
SUPPORTED = Claim(claim="30 hour battery", supported=True)


async def test_run_row_asks_a_follow_up_on_shown_products_and_has_the_judge_grade_it() -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("qna", "Battery of B0EAR00001"), AIMessage("About 30 hours.")]
    )
    search = tool_call_reply(tool_call("search_products", "s1", query="Voltix battery"))
    workers = ScriptedChatModel(replies=[search, report_reply("done", "30h", [EARBUDS.asin])])
    gateway = {"router-fast": coordinator, "agent-default": workers}
    graph = build_graph(gateway, AgentSettings(), InMemorySaver(serde=checkpoint_serializer()))
    claims_checked: list[tuple[str, Sequence[str], str]] = []
    rubrics_checked: list[tuple[str, str, str]] = []

    def new_context() -> RequestContext:
        index = FakeIndex([EARBUDS.asin])
        return fake_context(index, FakeCatalog([EARBUDS]), thread_id=str(uuid4()))

    async def check_claims(question: str, contexts: Sequence[str], answer: str) -> list[Claim]:
        claims_checked.append((question, contexts, answer))
        return [SUPPORTED]

    async def check_rubric(conversation: str, reply: str, rubric: str) -> bool:
        rubrics_checked.append((conversation, reply, rubric))
        return True

    result = await run_row(graph, new_context(), check_claims, check_rubric, ROW)

    assert result.answer == "About 30 hours."
    assert result.shown == "1. Voltix Buds Pro ($49.99)"
    # The coordinator saw the shown product, so it could resolve "its" without a search.
    first_prompt = coordinator.sent[0]
    assert any("B0EAR00001: Voltix Buds Pro ($49.99)" in str(m.content) for m in first_prompt)
    [(question, contexts, answer)] = claims_checked
    assert (question, answer) == (ROW.question, "About 30 hours.")
    assert contexts[0] == "Products shown so far:\n1. Voltix Buds Pro ($49.99)"
    assert contexts[1].startswith("[B0EAR00001] Voltix Buds Pro")
    [(conversation, reply, rubric)] = rubrics_checked
    assert conversation.endswith(
        "1. Voltix Buds Pro ($49.99)\nShopper: How long does its battery last?"
    )
    assert (reply, rubric) == ("About 30 hours.", ROW.rubric)
    assert scores(result) == {"correctness": 1.0, "faithfulness": 1.0}


def test_scores_cover_only_what_applies_to_the_row() -> None:
    dodge = RowResult(ROW, "1. Voltix", "I couldn't find that detail.", [], [], False)
    abstain = RowResult(MISSING, "1. Voltix", "The listing doesn't say.", [], [], True)
    unsupported = Claim(claim="it is waterproof", supported=False)
    guess = RowResult(MISSING, "1. Voltix", "Yes, IPX7.", ["ctx"], [unsupported], False)

    assert scores(dodge) == {"correctness": 0.0}
    assert scores(abstain) == {"correctness": 1.0}
    assert scores(guess) == {"correctness": 0.0, "faithfulness": 0.0}
    assert metrics([dodge, abstain, guess]) == {
        "correctness": 1 / 3,
        "faithfulness": 0.0,
    }
    report = format_report([dodge, abstain, guess])
    assert "| fact | 1 | 0.000 |" in report
    assert "| missing_spec | 2 | 0.500 |" in report
    assert "unsupported claims:\n- Is it waterproof?\n  it is waterproof" in report


def test_format_report_flags_leaked_raw_asins() -> None:
    leaked = RowResult(ROW, "1. Voltix", "Check out B0EAR00001.", [], [SUPPORTED], True)

    assert "replies that leaked raw ASINs:\n- How long does its battery last?\n  B0EAR00001" in (
        format_report([leaked])
    )


def test_an_ungraded_rubric_is_left_out_of_correctness() -> None:
    ungraded = RowResult(ROW, "1. Voltix", "30 hours.", [], [SUPPORTED], None)

    assert scores(ungraded) == {"faithfulness": 1.0}


def test_verdict_records_list_every_judge_verdict_with_what_a_person_needs_to_check_it() -> None:
    result = RowResult(ROW, "1. Voltix", "30 hours.", ["[B0EAR00001] ..."], [SUPPORTED], True)

    rubric, claim = verdict_records([result])

    assert rubric["id"] == "rubric-0"
    assert (rubric["shown"], rubric["rubric"], rubric["judge"]) == ("1. Voltix", ROW.rubric, True)
    assert claim["id"] == "claim-0-0"
    assert (claim["claim"], claim["search_results"]) == ("30 hour battery", ["[B0EAR00001] ..."])


def test_dataset_rows_load_and_cover_every_slice() -> None:
    rows = load_rows(GenerationRow, DATASET_FILES["generation"])

    assert len(rows) >= 30
    assert {row.slice for row in rows} == set(SLICES)
    # The smoke suite runs a prefix, so it must cover every slice too.
    assert {row.slice for row in rows[:30]} == set(SLICES)
