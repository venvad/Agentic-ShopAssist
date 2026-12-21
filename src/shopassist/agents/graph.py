"""The parent graph: the coordinator and one node per worker agent.

START → coordinator ─(Delegate)→ {qna,cart}_worker → coordinator …
                    └─(answer)→ output_guard → END
"""

from langchain_core.messages import AnyMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from shopassist.agents.context import RequestContext
from shopassist.agents.coordinator import PROMPT as COORDINATOR_PROMPT
from shopassist.agents.coordinator import Coordinator
from shopassist.agents.output_guard import output_guard
from shopassist.agents.specs import SPECS
from shopassist.agents.state import (
    AgentName,
    AgentReport,
    ParentState,
    TurnContext,
    WorkerResult,
    WorkerState,
)
from shopassist.agents.worker import FALLBACK_REFERENCES, WorkerGraph, build_worker
from shopassist.config import AgentSettings
from shopassist.domain.models import Product
from shopassist.llm.gateway import ChatModels

EVIDENCE_CHARS = 8000  # catalog results passed to the coordinator per delegation (~2k tokens)

ParentGraph = CompiledStateGraph[ParentState, None, ParentState, ParentState]


def build_graph(
    models: ChatModels,
    settings: AgentSettings,
    checkpointer: BaseCheckpointSaver[str] | None,
) -> ParentGraph:
    """Compile the chat graph. Start each user message with
    `{"messages": [HumanMessage(text)], "turn": TurnContext(turn_id=...)}`.
    """
    graph = StateGraph(ParentState)
    graph.add_node(
        "coordinator",
        Coordinator(models["router-fast"], settings.history_tokens, settings.turn_token_budget),
    )
    for spec in SPECS.values():
        _add_worker(graph, spec.name, build_worker(spec, models["agent-default"]))
    graph.add_node("output_guard", output_guard)
    graph.add_edge(START, "coordinator")
    graph.add_conditional_edges(
        "coordinator", _next_step, [*(_worker_node(name) for name in SPECS), "output_guard"]
    )
    graph.add_edge("output_guard", END)
    return graph.compile(checkpointer=checkpointer)


def checkpoint_serializer() -> JsonPlusSerializer:
    """The serializer for checkpointers of this graph.

    LangGraph only loads the custom types it's told about (and will soon refuse the rest).
    """
    return JsonPlusSerializer(allowed_msgpack_modules=[TurnContext, WorkerResult])


def prompt_versions() -> dict[str, str]:
    """The prompt file each agent runs, such as `{"qna": "qna.v4"}`, for trace metadata."""
    return {"coordinator": COORDINATOR_PROMPT} | {name: s.prompt for name, s in SPECS.items()}


def _worker_node(agent: AgentName) -> str:
    return f"{agent}_worker"


def _add_worker(
    graph: StateGraph[ParentState, None, ParentState, ParentState],
    agent: AgentName,
    worker: WorkerGraph,
) -> None:
    # A closure, not a `partial`: LangGraph finds a node's subgraph through its closure, and
    # `_pending_approval` (runner.py) reads the paused worker's own state.
    async def run(state: ParentState, config: RunnableConfig) -> dict[str, object]:
        return await _run_worker(agent, worker, state, config)

    graph.add_node(_worker_node(agent), run)
    graph.add_edge(_worker_node(agent), "coordinator")


def _next_step(state: ParentState) -> str:
    pending = state.turn.pending
    return _worker_node(pending.agent) if pending else "output_guard"


async def _run_worker(
    agent: AgentName, worker: WorkerGraph, state: ParentState, config: RunnableConfig
) -> dict[str, object]:
    """Run the delegated task on a worker and fold its result into the turn."""
    turn = state.turn
    if turn.pending is None:
        msg = f"{_worker_node(agent)} ran without a pending delegation"
        raise RuntimeError(msg)
    task = turn.pending.task
    # When an approval resumes the run, this node starts again from the top. Everything before
    # this call must therefore be free of side effects; the worker picks up where it paused.
    finished = WorkerState.model_validate(await worker.ainvoke(WorkerState(task=task), config))
    result = finished.result or WorkerResult(status="failed", summary="No result.")
    # Remember the products the worker showed, even when it only asked the shopper a question.
    shown = result.references or finished.retrieved_asins[:FALLBACK_REFERENCES]
    catalog = RequestContext.from_config(config).catalog
    products = await catalog.get_many(shown) if shown else {}
    evidence = _evidence(result, finished.scratchpad)
    report = AgentReport(agent=agent, task=task, result=result, evidence=evidence)
    update = {
        "pending": None,
        "tokens_used": turn.tokens_used + finished.tokens_used,
        "worker_results": [*turn.worker_results, report],
        "references": list(dict.fromkeys([*turn.references, *result.references])),
    }
    return {
        "turn": turn.model_copy(update=update),
        "product_context": {asin: _label(p) for asin, p in products.items()},
    }


def _evidence(result: WorkerResult, messages: list[AnyMessage]) -> list[str]:
    """The search results the coordinator may quote: only for a `done` result, and only about
    the products it names.

    A worker that needs the shopper's input searched without settling on anything; shown those
    hits, the coordinator tends to recommend them instead of asking. Products the worker passed
    over have no product card, so the answer must not mention them either.
    """
    if result.status != "done":
        return []
    kept: list[str] = []
    size = 0
    for message in messages:
        if not isinstance(message, ToolMessage) or not message.artifact:
            continue
        for asin, entry in message.artifact.get("evidence", []):
            if asin not in result.references or entry in kept:
                continue
            size += len(entry)
            if size > EVIDENCE_CHARS:
                return kept
            kept.append(entry)
    return kept


def _label(product: Product) -> str:
    """`title ($price)`, as the coordinator sees a product it can refer to."""
    price = f"${product.price:.2f}" if product.price is not None else "price unavailable"
    return f"{product.title} ({price})"
