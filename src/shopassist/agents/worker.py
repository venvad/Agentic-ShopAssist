"""The worker subgraph every agent runs, configured by its `AgentSpec` (spec §10.1, §10.3).

START → worker_llm ─(WorkerResult, plain text or refusal)→ END
             └─(tool calls)→ execute_tools ─→ worker_llm      (fewer than max_steps rounds)
                                           └→ force_result → END
"""

import asyncio
from importlib.resources import files
from typing import cast

from langchain_core.language_models import LanguageModelInput
from langchain_core.messages import AIMessage, AnyMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable, RunnableConfig
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from pydantic import ValidationError

from shopassist.agents.specs import AgentSpec
from shopassist.agents.state import WorkerResult, WorkerState
from shopassist.agents.tools.registry import run_tool
from shopassist.llm.gateway import LLMGateway

FALLBACK_REFERENCES = 5  # how many retrieved ASINs to cite when the model cites none

ChatRunnable = Runnable[LanguageModelInput, BaseMessage]
WorkerGraph = CompiledStateGraph[WorkerState, None, WorkerState, WorkerState]


def build_worker(spec: AgentSpec, gateway: LLMGateway) -> WorkerGraph:
    """Compile the worker graph for one agent; it's invoked with `{"task": ...}`."""
    prompt = (files("shopassist.agents") / "prompts" / f"{spec.prompt}.jinja").read_text("utf-8")
    system = SystemMessage(prompt)
    tools = {tool_def.name: tool_def for tool_def in spec.tools}
    model = gateway.chat(spec.model_group)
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
            "result": _result_if_finished(reply, state.retrieved_asins),
        }

    async def execute_tools(state: WorkerState, config: RunnableConfig) -> dict[str, object]:
        calls = _latest_ai_message(state.scratchpad).tool_calls
        observations = await asyncio.gather(*(run_tool(tools, call, config) for call in calls))
        found = [asin for message in observations for asin in message.artifact["asins"]]
        return {
            "scratchpad": observations,
            "retrieved_asins": list(dict.fromkeys([*state.retrieved_asins, *found])),
        }

    async def force_result(state: WorkerState) -> dict[str, object]:
        reply = await _invoke_model(model_result_only, system, state)
        result = _result_if_finished(reply, state.retrieved_asins)
        return {
            "scratchpad": [reply],
            "result": result or _text_result(reply.text, state.retrieved_asins),
        }

    def after_llm(state: WorkerState) -> str:
        return END if state.result else "execute_tools"

    def after_tools(state: WorkerState) -> str:
        return "force_result" if state.steps >= spec.max_steps else "worker_llm"

    graph = StateGraph(WorkerState)
    graph.add_node("worker_llm", worker_llm)
    graph.add_node("execute_tools", execute_tools)
    graph.add_node("force_result", force_result)
    graph.add_edge(START, "worker_llm")
    graph.add_conditional_edges("worker_llm", after_llm, ["execute_tools", END])
    graph.add_conditional_edges("execute_tools", after_tools, ["worker_llm", "force_result"])
    graph.add_edge("force_result", END)
    # checkpointer=None: inherit the parent graph's checkpointer once there is one (M4).
    return graph.compile(checkpointer=None, name=spec.name)


async def _invoke_model(
    model: ChatRunnable, system: SystemMessage, state: WorkerState
) -> AIMessage:
    reply = await model.ainvoke([system, HumanMessage(state.task), *state.scratchpad])
    return cast("AIMessage", reply)  # chat models always reply with an AIMessage


def _result_if_finished(reply: AIMessage, retrieved: list[str]) -> WorkerResult | None:
    """The worker's result if this reply ends the run, or None if it asks for tools."""
    # A provider safety refusal is a final answer, not an error to retry (spec §9).
    if reply.response_metadata.get("finish_reason") == "content_filter":
        return WorkerResult(status="failed", summary="declined")
    for call in reply.tool_calls:
        if call["name"] == WorkerResult.__name__:
            try:
                reported = WorkerResult.model_validate(call["args"])
            except ValidationError:
                return _salvage_worker_result(call["args"], reply.text, retrieved)
            return _with_verified_references(reported, retrieved)
    if reply.tool_calls:
        return None
    return _text_result(reply.text, retrieved)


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


def _latest_ai_message(messages: list[AnyMessage]) -> AIMessage:
    return next(m for m in reversed(messages) if isinstance(m, AIMessage))
