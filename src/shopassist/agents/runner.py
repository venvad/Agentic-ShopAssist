"""Runs a turn of the chat graph and streams it as client events."""

import asyncio
import time
from collections.abc import AsyncGenerator, Mapping, Sequence
from typing import Any, Literal, cast
from uuid import UUID, uuid4

import anyio
import structlog
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langchain_core.runnables import RunnableConfig
from langgraph.types import Command, Interrupt, StateSnapshot

from shopassist.agents.approval import ApprovalRequest, Decision
from shopassist.agents.context import RequestContext
from shopassist.agents.events import (
    AgentStep,
    AnswerCompleted,
    ApprovalRequired,
    CartView,
    ChatMessage,
    ErrorCode,
    ErrorEvent,
    Heartbeat,
    PendingApproval,
    ProductCard,
    ReservationView,
    StepStatus,
    StreamEvent,
    ToolCalled,
    TurnStarted,
)
from shopassist.agents.graph import ParentGraph, prompt_versions
from shopassist.agents.state import AgentName, ParentState, TurnContext
from shopassist.domain.errors import LLMUnavailableError
from shopassist.observability.logging import user_hash
from shopassist.observability.metrics import emit

log = structlog.get_logger()

HEARTBEAT_S = 15.0  # sent after this long without another event; it also renews the run lease
WORKER_SUFFIX = "_worker"

# What `graph.astream(..., stream_mode=[...], subgraphs=True)` yields: (namespace, mode, data).
# `data` is a node-to-update mapping for "updates" and the writer's payload for "custom".
type Chunk = tuple[tuple[str, ...], str, Any]
type GraphInput = ParentState | Command[str]  # a new turn, or the answer to an approval
# How a stream ended: "cancelled" when the client went away or the lease was lost.
type TurnOutcome = Literal["answered", "approval_required", "cancelled"] | ErrorCode


class EventTranslator:
    """Turns LangGraph stream chunks into client events; the only code that knows that format.

    It also numbers the events of one stream, including those the runner builds itself.
    """

    def __init__(self, turn_id: str) -> None:
        self.turn_id = turn_id
        self.interrupt: Interrupt | None = None
        self.completed: TurnContext | None = None
        self._seq = 0

    def next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def error(self, code: ErrorCode, message: str, *, retryable: bool) -> ErrorEvent:
        """The event that ends a failed turn."""
        return ErrorEvent(
            seq=self.next_seq(),
            turn_id=self.turn_id,
            code=code,
            message=message,
            retryable=retryable,
        )

    def translate(self, chunk: Chunk) -> list[StreamEvent]:
        namespace, mode, data = chunk
        if mode == "custom":  # written by a worker's execute_tools as each tool starts
            called = ToolCalled(
                seq=self.next_seq(),
                turn_id=self.turn_id,
                agent=data["agent"],
                tool=data["tool"],
                summary=data["summary"],
            )
            return [called]
        if namespace:  # a worker's own steps; the client only sees its tool calls
            return []
        events: list[StreamEvent] = []
        for node, update in data.items():
            if node == "__interrupt__":
                self.interrupt = update[0]
            elif node == "output_guard":
                self.completed = update["turn"]
            elif node == "coordinator" and (pending := update["turn"].pending):
                events.append(self._agent_step(pending.agent, "started"))
            elif node.endswith(WORKER_SUFFIX):
                # graph.py names each worker node after its agent
                agent = cast("AgentName", node.removesuffix(WORKER_SUFFIX))
                events.append(self._agent_step(agent, "finished"))
        return events

    def approval_required(self, interrupt: Interrupt) -> ApprovalRequired:
        request = ApprovalRequest.model_validate(interrupt.value)
        return ApprovalRequired(
            seq=self.next_seq(),
            turn_id=self.turn_id,
            interrupt_id=interrupt.id,
            actions=request.actions,
        )

    def _agent_step(self, agent: AgentName, status: StepStatus) -> AgentStep:
        return AgentStep(seq=self.next_seq(), turn_id=self.turn_id, agent=agent, status=status)


class AgentRunner:
    """Streams turns of the chat graph: progress, approval requests and the final answer.

    Each request, including a resume, has one deadline for the graph and final response reads.
    A separate task keeps heartbeats flowing and cancellation away from generator yields.
    """

    def __init__(
        self,
        graph: ParentGraph,
        turn_timeout_s: float,
        *,
        callbacks: Sequence[BaseCallbackHandler] = (),
        app_version: str = "dev",
    ) -> None:
        """`callbacks` see every run, such as the LangSmith tracer when tracing is on."""
        self._graph = graph
        self._turn_timeout_s = turn_timeout_s
        self._callbacks = list(callbacks)
        self._app_version = app_version

    def run_turn(self, ctx: RequestContext, text: str) -> AsyncGenerator[StreamEvent]:
        """Answer a new user message on the context's thread."""
        turn = TurnContext(turn_id=str(uuid4()))
        # A fresh `turn` resets every per-turn field; `product_context` keeps the thread's entries.
        graph_input = ParentState(messages=[HumanMessage(text)], turn=turn)
        return self._stream(ctx, graph_input, EventTranslator(turn.turn_id))

    def resume(
        self, ctx: RequestContext, pending: PendingApproval, decisions: Mapping[str, Decision]
    ) -> AsyncGenerator[StreamEvent]:
        """Continue the paused turn with the shopper's decisions, keyed by action ID.

        The caller has read `pending` from `pending_approval` and checked the decisions against it.
        """
        command: Command[str] = Command(
            resume={key: d.model_dump() for key, d in decisions.items()}
        )
        return self._stream(ctx, command, EventTranslator(pending.turn_id))

    async def pending_approval(self, ctx: RequestContext) -> PendingApproval | None:
        """The approval the thread's turn is paused on, if any."""
        return _pending_approval(await self._graph.aget_state(ctx.to_config(), subgraphs=True))

    async def thread_state(
        self, ctx: RequestContext
    ) -> tuple[list[ChatMessage], PendingApproval | None]:
        """The conversation so far and the approval its turn is paused on, from one state read."""
        state = await self._graph.aget_state(ctx.to_config(), subgraphs=True)
        # The parent graph stores only the shopper's messages and final answers (state.py).
        messages = [
            ChatMessage(role="user" if isinstance(m, HumanMessage) else "assistant", text=m.text)
            for m in state.values.get("messages", [])
        ]
        return messages, _pending_approval(state)

    async def _stream(
        self, ctx: RequestContext, graph_input: GraphInput, events: EventTranslator
    ) -> AsyncGenerator[StreamEvent]:
        trace_id = uuid4()
        structlog.contextvars.bind_contextvars(
            thread_id=ctx.thread_id, turn_id=events.turn_id, trace_id=str(trace_id)
        )
        config = self._run_config(ctx, events.turn_id, trace_id)
        yield TurnStarted(seq=events.next_seq(), turn_id=events.turn_id, trace_id=str(trace_id))
        started = time.perf_counter()
        outcome: TurnOutcome = "cancelled"  # unless the stream reaches one of the endings below
        progress: asyncio.Queue[StreamEvent | None] = asyncio.Queue()
        deadline = asyncio.timeout(self._turn_timeout_s)
        # A resumed turn may fail after making the approved change; a blind retry would repeat it.
        resumed = isinstance(graph_input, Command)
        advice = "Check your cart before trying again." if resumed else "Please try again."

        run = asyncio.create_task(self._execute(graph_input, config, events, progress, deadline))
        run.add_done_callback(lambda _: progress.put_nowait(None))
        try:
            while True:
                try:
                    event = await asyncio.wait_for(progress.get(), HEARTBEAT_S)
                except TimeoutError:
                    # A progress event may already have taken the next sequence number.
                    if progress.empty() and not run.done():
                        yield Heartbeat(seq=events.next_seq(), turn_id=events.turn_id)
                    continue
                if event is None:
                    break
                yield event
            final = run.result()
            outcome = "approval_required" if isinstance(final, ApprovalRequired) else "answered"
            yield final
        except LLMUnavailableError:
            outcome = "llm_unavailable"
            message = f"The assistant's models are unavailable. {advice}"
            yield events.error(outcome, message, retryable=True)
        except Exception as exc:
            # A dependency can raise TimeoutError before the stream's own deadline.
            if isinstance(exc, TimeoutError) and deadline.expired():
                outcome = "turn_timeout"
                yield events.error(outcome, f"That took too long. {advice}", retryable=True)
            else:
                log.exception("turn.failed")
                outcome = "internal"
                message = f"Something went wrong. {advice}" if resumed else "Something went wrong."
                yield events.error(outcome, message, retryable=False)
        finally:
            # Stop the graph before the caller releases the lease, so a checkpoint still being
            # written can't land in the next turn. Shielded, because after a client disconnect
            # Starlette cancels every await in this task; gather also collects any error the
            # client didn't stay to hear about.
            run.cancel()
            with anyio.CancelScope(shield=True):
                await asyncio.gather(run, return_exceptions=True)
            emit("turn.duration_ms", (time.perf_counter() - started) * 1000, "Milliseconds")
            emit("turn.outcome", 1, "Count", outcome=outcome)

    def _run_config(self, ctx: RequestContext, turn_id: str, trace_id: UUID) -> RunnableConfig:
        """The config of one run: `trace_id` names its root run, and the metadata lets LangSmith
        group a thread's turns and tell prompt versions apart.
        """
        return {
            **ctx.to_config(),
            "run_id": trace_id,
            "run_name": "turn",
            "callbacks": self._callbacks,
            "metadata": {
                "user_hash": user_hash(ctx.user_id),
                "thread_id": ctx.thread_id,
                "turn_id": turn_id,
                "prompt_versions": prompt_versions(),
                "version": self._app_version,
            },
        }

    async def _execute(
        self,
        graph_input: GraphInput,
        config: RunnableConfig,
        events: EventTranslator,
        progress: asyncio.Queue[StreamEvent | None],
        deadline: asyncio.Timeout,
    ) -> AnswerCompleted | ApprovalRequired:
        # Persist each step's checkpoint before the next step starts on a resumed turn, so the
        # approval is durably cleared before an approved cart write can run.
        durability: Literal["sync", "async"] = (
            "sync" if isinstance(graph_input, Command) else "async"
        )
        async with deadline:
            async for chunk in self._graph.astream(
                graph_input,
                config,
                stream_mode=["updates", "custom"],
                subgraphs=True,
                durability=durability,
            ):
                for event in events.translate(cast("Chunk", chunk)):
                    progress.put_nowait(event)
            # Only offer an approval once the graph has finished saving its checkpoint.
            if events.interrupt:
                return events.approval_required(events.interrupt)

            ctx = RequestContext.from_config(config)
            turn = events.completed
            if turn is None or turn.answer is None:
                msg = "Graph ended without an answer or approval"
                raise RuntimeError(msg)
            cart = await ctx.carts.get(ctx.user_id)
            holds = await ctx.inventory.list_reservations(ctx.user_id)
            needed = list(dict.fromkeys([*turn.references, *(h.asin for h in holds)]))
            catalog = await ctx.catalog.get_many(needed) if needed else {}
            cart_view = CartView.model_validate(cart, from_attributes=True).model_copy(
                update={
                    "reservations": [
                        ReservationView(
                            asin=h.asin,
                            title=catalog[h.asin].title if h.asin in catalog else h.asin,
                            quantity=h.quantity,
                            warehouse_id=h.warehouse_id,
                            expires_at=h.expires_at,
                        )
                        for h in holds
                    ]
                }
            )
            return AnswerCompleted(
                seq=events.next_seq(),
                turn_id=events.turn_id,
                answer=turn.answer,
                products=[
                    ProductCard.model_validate(catalog[asin], from_attributes=True)
                    for asin in turn.references
                    if asin in catalog
                ],
                cart=cart_view,
            )


def _pending_approval(state: StateSnapshot) -> PendingApproval | None:
    """The approval the paused worker is still waiting on.

    Read from the worker, not the parent: the parent keeps an answered interrupt until the worker
    finishes, so a turn that failed after its approval was used would ask for it again.
    """
    interrupts = [
        interrupt
        for task in state.tasks
        if isinstance(task.state, StateSnapshot)
        for interrupt in task.state.interrupts
    ]
    if not interrupts:
        return None
    interrupt = interrupts[0]
    turn: TurnContext = state.values["turn"]
    request = ApprovalRequest.model_validate(interrupt.value)
    return PendingApproval(interrupt_id=interrupt.id, turn_id=turn.turn_id, actions=request.actions)
