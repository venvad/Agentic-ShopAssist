"""Chat models that reply from a script, for offline graph and API tests."""

import asyncio
from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, ToolCall
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field, SkipValidation


class ScriptedChatModel(BaseChatModel):
    """Replies with `replies` in order, and records what each call was sent.

    A reply that is an exception is raised instead, as a failing provider would.
    """

    replies: SkipValidation[list[AIMessage | Exception]]
    sent: list[list[BaseMessage]] = Field(default_factory=list)  # the messages of each call
    bound_tools: list[list[str]] = Field(default_factory=list)  # tool names bound for each call

    @property
    def _llm_type(self) -> str:
        return "scripted"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,  # what a binding adds, such as `tools`
    ) -> ChatResult:
        if not self.replies:
            msg = "the script has no reply left"
            raise AssertionError(msg)
        self.sent.append(list(messages))
        self.bound_tools.append([tool["function"]["name"] for tool in kwargs.get("tools", [])])
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type[BaseModel] | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        formatted = [convert_to_openai_tool(tool) for tool in tools]
        return self.bind(tools=formatted, tool_choice=tool_choice, **kwargs)


class SlowChatModel(ScriptedChatModel):
    """Waits `delay_s` before each scripted reply; a cancelled call uses up no reply."""

    delay_s: float
    started: SkipValidation[asyncio.Event] = Field(default_factory=asyncio.Event)
    stopped: bool = False  # set once a cancelled call has finished unwinding

    async def _agenerate(
        self, messages: list[BaseMessage], *args: Any, **kwargs: Any
    ) -> ChatResult:
        self.started.set()
        try:
            await asyncio.sleep(self.delay_s)
        except asyncio.CancelledError:
            await asyncio.sleep(0.05)  # like a real client closing its connection
            self.stopped = True
            raise
        return self._generate(messages, *args, **kwargs)


def tool_call(name: str, call_id: str, **args: Any) -> ToolCall:
    return ToolCall(name=name, args=args, id=call_id, type="tool_call")


def tool_call_reply(*tool_calls: ToolCall) -> AIMessage:
    return AIMessage(content="", tool_calls=list(tool_calls))


def report_reply(status: str, summary: str, references: list[str]) -> AIMessage:
    """A worker reply that calls `WorkerResult`."""
    args = {"status": status, "summary": summary, "references": references}
    return tool_call_reply(tool_call("WorkerResult", "result", **args))


def delegate_reply(agent: str, task: str, call_id: str = "delegate") -> AIMessage:
    """A coordinator reply that calls `Delegate`."""
    return tool_call_reply(tool_call("Delegate", call_id, agent=agent, task=task))
