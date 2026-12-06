"""The coordinator: delegates the shopper's request to agents, then answers (spec §10.4)."""

from importlib.resources import files

import structlog
from jinja2 import Environment, StrictUndefined
from langchain_core.messages import AIMessage, SystemMessage, trim_messages
from langchain_core.messages.utils import count_tokens_approximately
from pydantic import ValidationError

from shopassist.agents.specs import SPECS
from shopassist.agents.state import Delegate, ParentState
from shopassist.llm.gateway import LLMGateway, call_model

log = structlog.get_logger()

MODEL_GROUP = "router-fast"
PROMPT = "coordinator.v1"
MAX_STEPS = 6  # the last step must answer: it gets no tools
FALLBACK_ANSWER = "Sorry, I couldn't complete that request. Please try again."
REFUSAL_ANSWER = "Sorry, I can't help with that request."


class Coordinator:
    """The coordinator node: sets `turn.pending` to delegate, or `turn.answer` to finish."""

    def __init__(self, gateway: LLMGateway, history_tokens: int, token_budget: int) -> None:
        template = (files("shopassist.agents") / "prompts" / f"{PROMPT}.jinja").read_text("utf-8")
        environment = Environment(undefined=StrictUndefined, autoescape=False)  # noqa: S701 - not HTML
        # Rendered once, so the system prompt is byte-identical on every call and can be cached.
        self._system = SystemMessage(
            environment.from_string(template).render(agents=SPECS.values())
        )
        self._model = gateway.chat(MODEL_GROUP)
        # tool_choice="auto": current Claude models reject a forced tool choice.
        self._model_with_delegate = self._model.bind_tools([Delegate], tool_choice="auto")
        self._history_tokens = history_tokens
        self._token_budget = token_budget

    async def __call__(self, state: ParentState) -> dict[str, object]:
        turn = state.turn
        steps = turn.coordinator_steps + 1
        must_answer = steps >= MAX_STEPS or turn.tokens_used > self._token_budget
        history = trim_messages(
            state.messages,
            max_tokens=self._history_tokens,
            token_counter=count_tokens_approximately,
            strategy="last",
            start_on="human",
        )
        messages = [self._system, SystemMessage(_render_turn_context(state)), *history]
        model = self._model if must_answer else self._model_with_delegate
        reply = await call_model(model, messages)
        # A provider safety refusal is a final answer, not an error to retry (spec §9).
        refused = reply.response_metadata.get("finish_reason") == "content_filter"
        delegate = None if (must_answer or refused) else _first_delegate(reply)
        if delegate:
            answer = None
        elif refused:
            answer = REFUSAL_ANSWER
        else:
            answer = reply.text or FALLBACK_ANSWER
        update = {
            "coordinator_steps": steps,
            "tokens_used": turn.tokens_used + _total_tokens(reply),
            "pending": delegate,
            "answer": answer,
        }
        return {"turn": turn.model_copy(update=update)}


def _first_delegate(reply: AIMessage) -> Delegate | None:
    """The delegation the reply asks for. A tool call wins over text; only the first one runs,
    so the coordinator sees each result before it routes again.
    """
    calls = [call for call in reply.tool_calls if call["name"] == Delegate.__name__]
    if not calls:
        return None
    if len(calls) > 1:
        log.info("coordinator.extra_delegates_dropped", dropped=len(calls) - 1)
    try:
        return Delegate.model_validate(calls[0]["args"])
    except ValidationError:
        log.warning("coordinator.invalid_delegate", args=calls[0]["args"])
        return None


def _render_turn_context(state: ParentState) -> str:
    """What the coordinator knows beyond the conversation: products shown so far and the
    results its agents reported for the current request.
    """
    products = [f"- {asin}: {label}" for asin, label in state.product_context.items()]
    reports = [
        f"{i}. {report.agent} was asked: {report.task}\n"
        f"   {report.result.status}: {report.result.summary}"
        for i, report in enumerate(state.turn.worker_results, start=1)
    ]
    return (
        "Products shown so far (ASIN: title (price)):\n"
        + ("\n".join(products) or "none")
        + "\n\nAgent results for the current request:\n"
        + ("\n".join(reports) or "none yet")
    )


def _total_tokens(reply: AIMessage) -> int:
    return reply.usage_metadata["total_tokens"] if reply.usage_metadata else 0
