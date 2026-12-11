"""The worker subgraph every agent runs, configured by its `AgentSpec`.

START → worker_llm ─(WorkerResult alone, plain text or refusal)→ END
             └─(tool calls)→ approval_gate → execute_tools ─→ worker_llm  (under max_steps)
                                                           └→ force_result → END
"""

import asyncio
from collections import Counter
from collections.abc import Mapping, Sequence
from importlib.resources import files

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolCall,
    ToolMessage,
)
from langchain_core.runnables import RunnableConfig
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from shopassist.agents.approval import request_approval
from shopassist.agents.specs import AgentSpec
from shopassist.agents.state import WorkerResult, WorkerState
from shopassist.agents.tools.catalog_tools import (
    get_product_details,
    search_products,
    search_reviews,
)
from shopassist.agents.tools.inventory_tools import check_availability
from shopassist.agents.tools.registry import Approval, ToolDef, run_tool, tool_error
from shopassist.llm.gateway import ChatRunnable, LLMGateway, call_model

FALLBACK_REFERENCES = 5  # how many retrieved ASINs to cite when the model cites none
# Catalog and stock reads: their output feeds the coordinator's evidence, evals and traces,
# and they are independent of each other, so one step's reads run together.
READ_TOOLS = {
    search_products.name,
    search_reviews.name,
    get_product_details.name,
    check_availability.name,
}
WorkerGraph = CompiledStateGraph[WorkerState, None, WorkerState, WorkerState]


def build_worker(spec: AgentSpec, gateway: LLMGateway) -> WorkerGraph:
    """Compile the worker graph for one agent; it's invoked with `{"task": ...}`."""
    prompt = (files("shopassist.agents") / "prompts" / f"{spec.prompt}.jinja").read_text("utf-8")
    system = SystemMessage(prompt)
    tools = {tool_def.name: tool_def for tool_def in spec.tools}
    model = gateway.chat("agent-default")
    # tool_choice="auto" for every agent: current Claude models reject a forced tool choice.
    model_with_tools = model.bind_tools(
        [*(tool_def.tool for tool_def in spec.tools), WorkerResult], tool_choice="auto"
    )
    model_result_only = model.bind_tools([WorkerResult], tool_choice="auto")

    async def worker_llm(state: WorkerState) -> dict[str, object]:
        reply = await _invoke_model(model_with_tools, system, state)
        return {
            "scratchpad": [reply],
            "steps": state.steps + 1,
            "tokens_used": state.tokens_used + _total_tokens(reply),
            "result": _result_if_finished(reply, state.retrieved_asins),
        }

    async def approval_gate(state: WorkerState, config: RunnableConfig) -> dict[str, object]:
        _, latest = _latest_ai_message(state.scratchpad)
        return await request_approval(tools, latest.tool_calls, config, state.pending_approval)

    async def execute_tools(state: WorkerState, config: RunnableConfig) -> dict[str, object]:
        # Only rejections or validation errors from this step sit after the latest AIMessage.
        ai_index, latest = _latest_ai_message(state.scratchpad)
        answered = {
            m.tool_call_id for m in state.scratchpad[ai_index + 1 :] if isinstance(m, ToolMessage)
        }
        unanswered = [call for call in latest.tool_calls if call["id"] not in answered]
        calls = [call for call in unanswered if call["name"] != WorkerResult.__name__]
        over_limit = _over_limit(tools, state.scratchpad[:ai_index], calls)
        write = get_stream_writer()
        for call in calls:
            if call["name"] in tools and call["id"] not in over_limit:
                write({"agent": spec.name, "tool": call["name"]})  # progress for the client
        if len(calls) > 1 and all(call["name"] in READ_TOOLS for call in calls):
            # If a read fails, cancel and join its siblings before releasing the thread lease.
            async with asyncio.TaskGroup() as group:
                reads = [
                    group.create_task(
                        _observe(tools, call, config, refuse=call["id"] in over_limit)
                    )
                    for call in calls
                ]
            observations = [read.result() for read in reads]
        else:
            # Cart and reservation tools read and change the same rows, so they run one at a
            # time, in the order the model asked. Run together, the second of two adds could
            # finish first and report a cart without the other product, and the model added it
            # again.
            # Each coroutine is created as it runs: one made ahead is never awaited if an
            # earlier call is cancelled.
            observations = [
                await _observe(
                    tools,
                    call,
                    config,
                    refuse=call["id"] in over_limit,
                    approval=state.approved.get(call["id"] or ""),
                )
                for call in calls
            ]
        found = [asin for message in observations for asin in message.artifact["asins"]]
        snippets = [m.text for m in observations if m.name in READ_TOOLS and m.status != "error"]
        # A report sent with these calls (see `_result_if_finished`) still needs an answer:
        # providers reject a tool call that has none.
        early = [_early_report(c) for c in unanswered if c["name"] == WorkerResult.__name__]
        return {
            "scratchpad": [*observations, *early],
            "retrieved_asins": list(dict.fromkeys([*state.retrieved_asins, *found])),
            "retrieved_snippets": [*state.retrieved_snippets, *snippets],
        }

    async def force_result(state: WorkerState) -> dict[str, object]:
        reply = await _invoke_model(model_result_only, system, state)
        # No tool can run here, so a report counts even next to a call the model made up.
        result = (
            _result_if_finished(reply, state.retrieved_asins)
            or _reported(reply, state.retrieved_asins)
            or _text_result(reply.text, state.retrieved_asins)
        )
        return {
            "scratchpad": [reply],
            "tokens_used": state.tokens_used + _total_tokens(reply),
            "result": result,
        }

    def after_llm(state: WorkerState) -> str:
        return END if state.result else "approval_gate"

    def after_tools(state: WorkerState) -> str:
        return "force_result" if state.steps >= spec.max_steps else "worker_llm"

    graph = StateGraph(WorkerState)
    graph.add_node("worker_llm", worker_llm)
    graph.add_node("approval_gate", approval_gate)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("force_result", force_result)
    graph.add_edge(START, "worker_llm")
    graph.add_conditional_edges("worker_llm", after_llm, ["approval_gate", END])
    graph.add_conditional_edges(
        "approval_gate",
        lambda state: "approval_gate" if state.pending_approval else "execute_tools",
        ["approval_gate", "execute_tools"],
    )
    graph.add_conditional_edges("execute_tools", after_tools, ["worker_llm", "force_result"])
    graph.add_edge("force_result", END)
    # checkpointer=None: the worker uses the parent graph's checkpointer, so an approval
    # interrupt resumes here without re-running earlier steps. Never True: separate
    # delegations would then share one worker state.
    return graph.compile(checkpointer=None, name=spec.name)


def _over_limit(
    tools: Mapping[str, ToolDef], earlier: Sequence[AnyMessage], calls: Sequence[ToolCall]
) -> set[str | None]:
    """The IDs of the calls in `calls` past their tool's `max_calls` for this worker run.

    Only calls that ran count: a call refused for bad arguments did nothing, and the model
    must be able to correct it.
    """
    used = Counter(m.name for m in earlier if isinstance(m, ToolMessage) and m.status != "error")
    over: set[str | None] = set()
    for call in calls:
        tool_def = tools.get(call["name"])
        if tool_def is None or tool_def.max_calls is None:
            continue
        if used[call["name"]] >= tool_def.max_calls:
            over.add(call["id"])
        used[call["name"]] += 1
    return over


async def _observe(
    tools: Mapping[str, ToolDef],
    call: ToolCall,
    config: RunnableConfig,
    *,
    refuse: bool,
    approval: Approval | None = None,
) -> ToolMessage:
    """Run the call, or refuse it because its tool is past its `max_calls`."""
    if refuse:
        limit = tools[call["name"]].max_calls
        return tool_error(
            call,
            "call_limit",
            f"{call['name']} can be called at most {limit} times per task. "
            "Report with WorkerResult using what you found, or say that nothing fits.",
        )
    return await run_tool(tools, call, config, approval=approval)


async def _invoke_model(
    model: ChatRunnable, system: SystemMessage, state: WorkerState
) -> AIMessage:
    return await call_model(model, [system, HumanMessage(state.task), *state.scratchpad])


def _total_tokens(reply: AIMessage) -> int:
    return reply.usage_metadata["total_tokens"] if reply.usage_metadata else 0


def _result_if_finished(reply: AIMessage, retrieved: list[str]) -> WorkerResult | None:
    """The worker's result if this reply ends the run, or None if it asks for tools."""
    # A provider safety refusal is a final answer, not an error to retry.
    if reply.response_metadata.get("finish_reason") == "content_filter":
        return WorkerResult(status="failed", summary="declined")
    ids = [call["id"] for call in reply.tool_calls]
    if any(not key or not key.strip() for key in ids) or len(set(ids)) != len(ids):
        return WorkerResult(status="failed", summary="Tool call IDs must be nonempty and unique.")
    # A report sent in the same step as tool calls was written before they ran. Ending on it
    # skipped the approval gate and the tools, and the shopper was told "added to your cart"
    # with nothing added. The tools run first, and the model reports again from their results.
    if any(call["name"] != WorkerResult.__name__ for call in reply.tool_calls):
        return None
    return _reported(reply, retrieved) or _text_result(reply.text, retrieved)


def _reported(reply: AIMessage, retrieved: list[str]) -> WorkerResult | None:
    """The result the reply's first `WorkerResult` call reports, if it has one."""
    for call in reply.tool_calls:
        if call["name"] == WorkerResult.__name__:
            try:
                reported = WorkerResult.model_validate(call["args"])
            except ValidationError:
                return _salvage_worker_result(call["args"], reply.text, retrieved)
            return _with_verified_references(reported, retrieved)
    return None


def _early_report(call: ToolCall) -> ToolMessage:
    return tool_error(
        call,
        "report_too_early",
        "WorkerResult was sent together with other tool calls, before their results, so it "
        "was ignored. Read the results, then call WorkerResult on its own.",
    )


def _salvage_worker_result(
    args: dict[str, object], fallback_text: str, retrieved: list[str]
) -> WorkerResult:
    """Salvage a `WorkerResult` call when a field failed validation (a reply with a tool call
    rarely carries plain text of its own).
    """
    raw_summary = args.get("summary")
    summary = raw_summary if isinstance(raw_summary, str) else fallback_text
    if not summary.strip():
        return WorkerResult(status="failed", summary="The worker gave no answer.")
    match args.get("status"):
        case "done" | "needs_user_input" | "failed" as status:
            pass
        case _:
            status = "done"
    raw_refs = args.get("references")
    refs = [r for r in raw_refs if isinstance(r, str)] if isinstance(raw_refs, list) else []
    return _with_verified_references(
        WorkerResult(status=status, summary=summary, references=refs), retrieved
    )


def _with_verified_references(result: WorkerResult, retrieved: list[str]) -> WorkerResult:
    """Keep only references a tool actually returned, so the model can't cite made-up ASINs."""
    references = list(dict.fromkeys(asin for asin in result.references if asin in retrieved))
    if not references and result.status == "done":
        references = retrieved[:FALLBACK_REFERENCES]
    return result.model_copy(update={"references": references})


def _text_result(summary: str, retrieved: list[str]) -> WorkerResult:
    """Treat text as the answer, citing the products the tools returned. No text is a failure."""
    if not summary.strip():
        return WorkerResult(status="failed", summary="The worker gave no answer.")
    return WorkerResult(status="done", summary=summary, references=retrieved[:FALLBACK_REFERENCES])


def _latest_ai_message(messages: list[AnyMessage]) -> tuple[int, AIMessage]:
    return next(
        (i, m)
        for i in range(len(messages) - 1, -1, -1)
        if isinstance((m := messages[i]), AIMessage)
    )
