"""The runner streams a turn of the real graph as client events, with scripted models."""

import asyncio
import json
from typing import Any
from unittest.mock import AsyncMock
from uuid import UUID

import httpx
import openai
import pytest
import structlog
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from shopassist.agents import runner as runner_module
from shopassist.agents.approval import Decision
from shopassist.agents.context import RequestContext
from shopassist.agents.events import (
    AgentStep,
    AnswerCompleted,
    ApprovalRequired,
    ErrorEvent,
    Heartbeat,
    StreamEvent,
    ToolCalled,
    TurnStarted,
)
from shopassist.agents.graph import build_graph, checkpoint_serializer, prompt_versions
from shopassist.agents.runner import AgentRunner
from shopassist.config import AgentSettings
from shopassist.domain.models import Cart
from shopassist.observability.logging import configure_logging
from tests.fakes.context import fake_context
from tests.fakes.llm import (
    ScriptedChatModel,
    SlowChatModel,
    delegate_reply,
    report_reply,
    tool_call,
    tool_call_reply,
)
from tests.fakes.ports import FakeCartStore, FakeCatalog, FakeIndex, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")


def _runner(
    coordinator: ScriptedChatModel,
    workers: list[AIMessage | Exception] | None = None,
    timeout_s: float = 60,
    callbacks: list[BaseCallbackHandler] | None = None,
) -> tuple[AgentRunner, RequestContext]:
    worker_model = ScriptedChatModel(replies=workers or [])
    gateway = {"router-fast": coordinator, "agent-default": worker_model}
    graph = build_graph(gateway, AgentSettings(), InMemorySaver(serde=checkpoint_serializer()))
    catalog = FakeCatalog([EARBUDS])
    context = fake_context(FakeIndex([EARBUDS.asin]), catalog, carts=FakeCartStore([EARBUDS]))
    runner = AgentRunner(graph, timeout_s, callbacks=callbacks or [], app_version="test-sha")
    return runner, context


async def _collect(events: Any) -> list[StreamEvent]:
    return [event async for event in events]


def _kinds(events: list[StreamEvent]) -> list[str]:
    return [event.type for event in events]


async def test_greeting_needs_no_checkpoint_reread_or_catalog_lookup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, context = _runner(ScriptedChatModel(replies=[AIMessage("Hello!")]))
    checkpoint = AsyncMock(wraps=runner._graph.aget_state)
    catalog = AsyncMock(wraps=context.catalog.get_many)
    monkeypatch.setattr(runner._graph, "aget_state", checkpoint)
    monkeypatch.setattr(context.catalog, "get_many", catalog)

    events = await _collect(runner.run_turn(context, "Hi"))

    checkpoint.assert_not_awaited()
    catalog.assert_not_awaited()
    assert isinstance(events[-1], AnswerCompleted)
    assert events[-1].answer == "Hello!"


async def test_a_question_streams_progress_then_the_answer_with_product_cards() -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("qna", "Find earbuds"), AIMessage("The Voltix Buds Pro.")]
    )
    workers = [
        tool_call_reply(tool_call("search_products", "s1", query="earbuds")),
        report_reply("done", "Voltix Buds Pro, $49.99", [EARBUDS.asin]),
    ]
    runner, context = _runner(coordinator, workers)

    events = await _collect(runner.run_turn(context, "Any earbuds?"))

    assert _kinds(events) == [
        "turn.started",
        "agent.step",
        "tool.call",
        "agent.step",
        "answer.completed",
    ]
    assert [e.seq for e in events] == [1, 2, 3, 4, 5]
    assert len({e.turn_id for e in events}) == 1
    started, step, tool, finished, answer = events
    assert isinstance(started, TurnStarted)
    assert step == AgentStep(seq=2, turn_id=step.turn_id, agent="qna", status="started")
    assert isinstance(tool, ToolCalled)
    assert (tool.agent, tool.tool, tool.summary) == (
        "qna",
        "search_products",
        "Searching the catalog",
    )
    assert isinstance(finished, AgentStep)
    assert finished.status == "finished"
    assert isinstance(answer, AnswerCompleted)
    assert answer.answer == "The Voltix Buds Pro."
    assert [p.asin for p in answer.products] == [EARBUDS.asin]
    assert answer.cart.items == []


async def test_the_completed_answer_names_products_instead_of_their_ids() -> None:
    coordinator = ScriptedChatModel(replies=[AIMessage(f"Want {EARBUDS.asin} in your cart?")])
    runner, context = _runner(coordinator)

    *_, answer = await _collect(runner.run_turn(context, "Any earbuds?"))

    assert isinstance(answer, AnswerCompleted)
    assert answer.answer == "Want Voltix Buds Pro in your cart?"


async def test_an_approval_pauses_the_turn_and_resuming_finishes_it() -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("cart", f"Add 1 of {EARBUDS.asin}"), AIMessage("Added.")]
    )
    workers = [
        tool_call_reply(
            tool_call("add_to_cart", "a1", items=[{"asin": EARBUDS.asin, "quantity": 1}])
        ),
        report_reply("done", "Cart: Voltix Buds Pro × 1", [EARBUDS.asin]),
    ]
    runner, context = _runner(coordinator, workers)

    paused = await _collect(runner.run_turn(context, "Add the buds"))
    pending = await runner.pending_approval(context)
    assert pending is not None
    resumed = await _collect(runner.resume(context, pending, {"a1": Decision(approved=True)}))

    assert _kinds(paused) == ["turn.started", "agent.step", "approval.required"]
    request = paused[-1]
    assert isinstance(request, ApprovalRequired)
    assert (request.interrupt_id, request.turn_id) == (pending.interrupt_id, pending.turn_id)
    assert [a.description for a in request.actions] == [
        "Add to cart: 1 × Voltix Buds Pro ($49.99 each)"
    ]
    assert _kinds(resumed) == ["turn.started", "tool.call", "agent.step", "answer.completed"]
    assert {e.turn_id for e in resumed} == {request.turn_id}  # the same turn, continued
    answer = resumed[-1]
    assert isinstance(answer, AnswerCompleted)
    assert [line.asin for line in answer.cart.items] == [EARBUDS.asin]
    assert await runner.pending_approval(context) is None


def _add_then(*after: AIMessage | Exception) -> list[AIMessage | Exception]:
    items = [{"asin": EARBUDS.asin, "quantity": 1}]
    return [tool_call_reply(tool_call("add_to_cart", "a1", items=items)), *after]


async def test_an_approval_used_before_the_turn_failed_is_not_offered_again() -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("cart", f"Add 1 of {EARBUDS.asin}"), AIMessage("It's in there.")]
    )
    outage = openai.APIConnectionError(request=httpx.Request("POST", "https://llm.invalid"))
    runner, context = _runner(coordinator, _add_then(outage))
    await _collect(runner.run_turn(context, "Add the buds"))
    pending = await runner.pending_approval(context)
    assert pending is not None

    events = await _collect(runner.resume(context, pending, {"a1": Decision(approved=True)}))

    error = events[-1]
    assert isinstance(error, ErrorEvent)
    assert error.message.endswith("Check your cart before trying again.")
    assert [i.quantity for i in (await context.carts.get(context.user_id)).items] == [1]
    assert await runner.pending_approval(context) is None
    assert (await runner.thread_state(context))[1] is None
    # The thread isn't stuck: the next message starts a turn of its own.
    answered = await _collect(runner.run_turn(context, "Did that work?"))
    assert _kinds(answered) == ["turn.started", "answer.completed"]


async def test_an_approval_is_not_offered_again_when_the_add_itself_timed_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = ScriptedChatModel(replies=[delegate_reply("cart", f"Add 1 of {EARBUDS.asin}")])
    runner, context = _runner(coordinator, _add_then(), timeout_s=0.1)
    await _collect(runner.run_turn(context, "Add the buds"))
    pending = await runner.pending_approval(context)
    assert pending is not None
    add = context.carts.add

    async def add_then_hang(*args: Any, **kwargs: Any) -> Cart:
        await add(*args, **kwargs)
        await asyncio.sleep(5)
        return Cart(())

    monkeypatch.setattr(context.carts, "add", add_then_hang)
    events = await _collect(runner.resume(context, pending, {"a1": Decision(approved=True)}))

    error = events[-1]
    assert isinstance(error, ErrorEvent)
    assert error.code == "turn_timeout"
    assert error.message.endswith("Check your cart before trying again.")
    assert [i.quantity for i in (await context.carts.get(context.user_id)).items] == [1]
    assert await runner.pending_approval(context) is None


async def test_a_resumed_approval_persists_its_checkpoint_before_writing_the_cart(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("cart", f"Add 1 of {EARBUDS.asin}"), AIMessage("Added.")]
    )
    runner, context = _runner(
        coordinator, _add_then(report_reply("done", "Added.", [EARBUDS.asin]))
    )
    await _collect(runner.run_turn(context, "Add the buds"))
    pending = await runner.pending_approval(context)
    assert pending is not None
    saver = runner._graph.checkpointer
    assert isinstance(saver, InMemorySaver)
    order: list[str] = []
    real_aput = saver.aput
    real_add = context.carts.add

    async def slow_aput(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.02)
        result = await real_aput(*args, **kwargs)
        order.append("checkpoint")
        return result

    async def traced_add(*args: Any, **kwargs: Any) -> Cart:
        order.append("cart_add")
        return await real_add(*args, **kwargs)

    monkeypatch.setattr(saver, "aput", slow_aput)
    monkeypatch.setattr(context.carts, "add", traced_add)
    events = await _collect(runner.resume(context, pending, {"a1": Decision(approved=True)}))

    assert events[-1].type == "answer.completed"
    assert order[0] == "checkpoint"
    assert order.index("checkpoint") < order.index("cart_add")


async def test_a_checkpoint_failure_on_resume_leaves_the_cart_untouched_and_approval_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("cart", f"Add 1 of {EARBUDS.asin}"), AIMessage("Added.")]
    )
    runner, context = _runner(
        coordinator, _add_then(report_reply("done", "Added.", [EARBUDS.asin]))
    )
    await _collect(runner.run_turn(context, "Add the buds"))
    pending = await runner.pending_approval(context)
    assert pending is not None
    saver = runner._graph.checkpointer
    assert isinstance(saver, InMemorySaver)
    with monkeypatch.context() as patch:
        failure = OSError("checkpoint write failed")
        patch.setattr(saver, "aput", AsyncMock(side_effect=failure))
        patch.setattr(saver, "aput_writes", AsyncMock(side_effect=failure))
        failed = await _collect(runner.resume(context, pending, {"a1": Decision(approved=True)}))

    error = failed[-1]
    assert isinstance(error, ErrorEvent)
    assert error.code == "internal"
    assert error.message.endswith("Check your cart before trying again.")
    assert (await context.carts.get(context.user_id)).items == ()
    assert await runner.pending_approval(context) == pending


async def test_an_approval_the_worker_never_received_can_be_answered_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("cart", f"Add 1 of {EARBUDS.asin}"), AIMessage("Not added.")]
    )
    runner, context = _runner(coordinator, _add_then(report_reply("failed", "Rejected.", [])))
    await _collect(runner.run_turn(context, "Add the buds"))
    pending = await runner.pending_approval(context)
    assert pending is not None
    with monkeypatch.context() as patch:
        patch.setattr(context.catalog, "get_many", AsyncMock(side_effect=OSError("database down")))
        await _collect(runner.resume(context, pending, {"a1": Decision(approved=True)}))

    assert await runner.pending_approval(context) == pending
    events = await _collect(runner.resume(context, pending, {"a1": Decision(approved=False)}))

    assert events[-1].type == "answer.completed"  # the new decision counts, not the lost one
    assert (await context.carts.get(context.user_id)).items == ()


async def test_every_model_failing_ends_with_a_retryable_error_event() -> None:
    failure = openai.APIConnectionError(request=httpx.Request("POST", "https://llm.invalid"))
    runner, context = _runner(ScriptedChatModel(replies=[failure]))

    events = await _collect(runner.run_turn(context, "Any earbuds?"))

    assert _kinds(events) == ["turn.started", "error"]
    error = events[-1]
    assert isinstance(error, ErrorEvent)
    assert (error.code, error.retryable) == ("llm_unavailable", True)


@pytest.mark.parametrize(
    "failure",
    [
        ValueError("bug"),
        openai.BadRequestError(
            "context overflow",
            response=httpx.Response(400, request=httpx.Request("POST", "https://llm.invalid")),
            body=None,
        ),
    ],
    ids=["unexpected", "bad-request"],
)
async def test_an_unexpected_failure_ends_with_an_internal_error_event(failure: Exception) -> None:
    runner, context = _runner(ScriptedChatModel(replies=[failure]))

    events = await _collect(runner.run_turn(context, "Any earbuds?"))

    error = events[-1]
    assert isinstance(error, ErrorEvent)
    assert (error.code, error.retryable) == ("internal", False)


async def test_a_turn_past_its_deadline_ends_with_a_timeout_error() -> None:
    slow = SlowChatModel(replies=[AIMessage("Too late.")], delay_s=5)
    runner, context = _runner(slow, timeout_s=0.05)

    events = await _collect(runner.run_turn(context, "Any earbuds?"))

    error = events[-1]
    assert isinstance(error, ErrorEvent)
    assert (error.code, error.retryable) == ("turn_timeout", True)


async def test_deadline_and_heartbeats_cover_final_cart_read(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(runner_module, "HEARTBEAT_S", 0.01)
    runner, context = _runner(ScriptedChatModel(replies=[AIMessage("Hello!")]), timeout_s=0.2)
    read_started = asyncio.Event()

    async def slow_cart(user_id: str) -> Cart:
        read_started.set()
        await asyncio.sleep(0.5)
        return Cart(())

    monkeypatch.setattr(context.carts, "get", slow_cart)
    events = [e async for e in runner.run_turn(context, "Hi") if read_started.is_set()]

    assert isinstance(events[-1], ErrorEvent)
    assert (events[-1].code, events[-1].retryable) == ("turn_timeout", True)
    assert isinstance(events[0], Heartbeat)
    assert _turn_metrics(capsys)["turn.outcome"]["outcome"] == "turn_timeout"


@pytest.mark.parametrize(
    "failure", [RuntimeError("search unavailable"), TimeoutError("db timeout")]
)
async def test_unexpected_search_failure_ends_the_stream_and_records_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], failure: Exception
) -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("qna", "Find earbuds"), AIMessage("No matches.")]
    )
    workers = [
        tool_call_reply(tool_call("search_products", "s1", query="earbuds")),
        report_reply("failed", "Search failed.", []),
    ]
    runner, context = _runner(coordinator, workers)
    monkeypatch.setattr(context.catalog, "search_products", AsyncMock(side_effect=failure))

    events = await _collect(runner.run_turn(context, "Any earbuds?"))

    assert _kinds(events) == ["turn.started", "agent.step", "tool.call", "error"]
    error = events[-1]
    assert isinstance(error, ErrorEvent)
    assert (error.code, error.retryable) == ("internal", False)
    assert str(failure) not in error.message
    assert _turn_metrics(capsys)["turn.outcome"]["outcome"] == "internal"


async def test_failed_search_cancels_other_reads_before_the_stream_ends(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner, context = _runner(
        ScriptedChatModel(replies=[delegate_reply("qna", "Find earbuds")]),
        [tool_call_reply(*(tool_call("search_products", q, query=q) for q in ("slow", "fail")))],
    )
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def search(query: str, *args: Any) -> None:
        if query == "fail":
            await started.wait()
            msg = "search failed"
            raise RuntimeError(msg)
        started.set()
        try:
            await asyncio.sleep(5)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    monkeypatch.setattr(context.catalog, "search_products", search)
    events = await _collect(runner.run_turn(context, "Any earbuds?"))

    assert isinstance(events[-1], ErrorEvent)
    assert cancelled.is_set()


async def test_heartbeats_are_sent_while_the_graph_is_busy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(runner_module, "HEARTBEAT_S", 0.01)
    slow = SlowChatModel(replies=[AIMessage("Here you go.")], delay_s=0.1)
    runner, context = _runner(slow)

    events = await _collect(runner.run_turn(context, "Any earbuds?"))

    assert any(isinstance(e, Heartbeat) for e in events)
    assert isinstance(events[-1], AnswerCompleted)


async def test_closing_the_stream_stops_the_graph_before_returning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(runner_module, "HEARTBEAT_S", 0.01)
    slow = SlowChatModel(replies=[AIMessage("Too late.")], delay_s=30)
    runner, context = _runner(slow)
    events = runner.run_turn(context, "Any earbuds?")

    async for event in events:
        if isinstance(event, Heartbeat):  # the graph is busy in the model call
            break
    await events.aclose()

    assert slow.stopped


async def test_hallucinated_tool_name_emits_no_progress_event() -> None:
    coordinator = ScriptedChatModel(
        replies=[delegate_reply("qna", "Find earbuds"), AIMessage("Sorry.")]
    )
    workers = [
        tool_call_reply(tool_call("drop_database", "bad1")),
        report_reply("failed", "No such tool.", []),
    ]
    runner, context = _runner(coordinator, workers)

    events = await _collect(runner.run_turn(context, "Any earbuds?"))

    assert not any(isinstance(e, ToolCalled) for e in events)
    assert isinstance(events[-1], AnswerCompleted)


async def test_turn_logs_carry_thread_turn_and_trace_ids(
    capsys: pytest.CaptureFixture[str],
) -> None:
    configure_logging("INFO", "test")
    structlog.contextvars.clear_contextvars()
    runner, context = _runner(ScriptedChatModel(replies=[ValueError("boom")]))

    try:
        events = await _collect(runner.run_turn(context, "Any earbuds?"))
    finally:
        structlog.contextvars.clear_contextvars()

    started = events[0]
    assert isinstance(started, TurnStarted)
    logged = [
        json.loads(line) for line in capsys.readouterr().out.splitlines() if '"turn.failed"' in line
    ]
    assert len(logged) == 1
    assert logged[0]["thread_id"] == context.thread_id
    assert logged[0]["turn_id"] == started.turn_id
    assert logged[0]["trace_id"] == started.trace_id


class RootRuns(BaseCallbackHandler):
    """Records the root run of each graph run, as a tracer such as LangSmith's would see it."""

    def __init__(self) -> None:
        self.runs: list[dict[str, Any]] = []

    def on_chain_start(
        self,
        serialized: dict[str, Any] | None,
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        metadata: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if parent_run_id is None:
            self.runs.append({"run_id": run_id, "name": kwargs.get("name"), "metadata": metadata})


async def test_a_turn_is_one_traced_run_whose_id_is_the_trace_id() -> None:
    root_runs = RootRuns()
    runner, context = _runner(
        ScriptedChatModel(replies=[AIMessage("Hello!")]), callbacks=[root_runs]
    )

    events = await _collect(runner.run_turn(context, "Hi"))

    started = events[0]
    assert isinstance(started, TurnStarted)
    (run,) = root_runs.runs
    assert str(run["run_id"]) == started.trace_id
    assert run["name"] == "turn"
    metadata = run["metadata"]
    assert metadata["thread_id"] == context.thread_id
    assert metadata["turn_id"] == started.turn_id
    assert metadata["prompt_versions"] == prompt_versions()
    assert metadata["version"] == "test-sha"
    assert len(metadata["user_hash"]) == 12
    assert context.user_id not in json.dumps(metadata, default=str)


def _turn_metrics(capsys: pytest.CaptureFixture[str]) -> dict[str, dict[str, Any]]:
    lines = capsys.readouterr().out.splitlines()
    records = [json.loads(line) for line in lines if '"_aws"' in line]
    return {name: r for r in records for name in ("turn.duration_ms", "turn.outcome") if name in r}


async def test_a_finished_turn_records_its_duration_and_outcome(
    capsys: pytest.CaptureFixture[str],
) -> None:
    runner, context = _runner(ScriptedChatModel(replies=[AIMessage("Hello!")]))

    await _collect(runner.run_turn(context, "Hi"))

    metrics = _turn_metrics(capsys)
    assert metrics["turn.outcome"]["outcome"] == "answered"
    assert metrics["turn.duration_ms"]["turn.duration_ms"] >= 0


async def test_a_failed_turn_records_its_error_code_as_the_outcome(
    capsys: pytest.CaptureFixture[str],
) -> None:
    failure = openai.APIConnectionError(request=httpx.Request("POST", "https://llm.invalid"))
    runner, context = _runner(ScriptedChatModel(replies=[failure]))

    await _collect(runner.run_turn(context, "Hi"))

    assert _turn_metrics(capsys)["turn.outcome"]["outcome"] == "llm_unavailable"
