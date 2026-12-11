"""The parent graph: the coordinator and one node per worker agent.

START → coordinator ─(Delegate)→ {qna,cart}_worker → coordinator …
                    └─(answer)→ output_guard → END
"""

from functools import partial

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from shopassist.agents.approval import ApprovalRequest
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
from shopassist.agents.tools.catalog_tools import entries_about
from shopassist.agents.worker import FALLBACK_REFERENCES, WorkerGraph, build_worker
from shopassist.config import AgentSettings
from shopassist.domain.models import Product
from shopassist.llm.gateway import LLMGateway

MAX_CONTEXTS = 20  # retrieved snippets kept per turn, so checkpoint rows stay small
# One tool output: up to 3 full listings from get_product_details (2,000 characters each, plus
# its title line and cut mark), so the judge reads what the coordinator read.
MAX_CONTEXT_CHARS = 7000
EVIDENCE_CHARS = 8000  # catalog results passed to the coordinator per delegation (~2k tokens)

ParentGraph = CompiledStateGraph[ParentState, None, ParentState, ParentState]


def build_graph(
    gateway: LLMGateway,
    settings: AgentSettings,
    checkpointer: BaseCheckpointSaver[str] | None,
) -> ParentGraph:
    """Compile the chat graph. Start each user message with
    `{"messages": [HumanMessage(text)], "turn": TurnContext(turn_id=...)}`.
    """
    graph = StateGraph(ParentState)
    graph.add_node(
        "coordinator", Coordinator(gateway, settings.history_tokens, settings.turn_token_budget)
    )
    for spec in SPECS.values():
        node = _worker_node(spec.name)
        graph.add_node(node, partial(_run_worker, spec.name, build_worker(spec, gateway)))
        graph.add_edge(node, "coordinator")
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
    return JsonPlusSerializer(allowed_msgpack_modules=[TurnContext, WorkerResult, ApprovalRequest])


def prompt_versions() -> dict[str, str]:
    """The prompt file each agent runs, such as `{"qna": "qna.v4"}`, for trace metadata."""
    return {"coordinator": COORDINATOR_PROMPT} | {name: s.prompt for name, s in SPECS.items()}


def _worker_node(agent: AgentName) -> str:
    return f"{agent}_worker"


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
    products = await RequestContext.from_config(config).catalog.get_many(shown)
    snippets = [s[:MAX_CONTEXT_CHARS] for s in finished.retrieved_snippets]
    evidence = _evidence(result, finished.retrieved_snippets)
    report = AgentReport(agent=agent, task=task, result=result, evidence=evidence)
    update = {
        "pending": None,
        "tokens_used": turn.tokens_used + finished.tokens_used,
        "worker_results": [*turn.worker_results, report],
        "references": list(dict.fromkeys([*turn.references, *result.references])),
        "retrieved_contexts": [*turn.retrieved_contexts, *snippets][:MAX_CONTEXTS],
    }
    return {
        "turn": turn.model_copy(update=update),
        "product_context": {asin: _label(p) for asin, p in products.items()},
    }


def _evidence(result: WorkerResult, snippets: list[str]) -> list[str]:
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
    for entry in entries_about(snippets, result.references):
        size += len(entry)
        if size > EVIDENCE_CHARS:
            break
        kept.append(entry)
    return kept


def _label(product: Product) -> str:
    """`title ($price)`, as the coordinator sees a product it can refer to."""
    price = f"${product.price:.2f}" if product.price is not None else "price unavailable"
    return f"{product.title} ({price})"
