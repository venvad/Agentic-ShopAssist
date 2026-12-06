"""A chat model that replies from a script, for offline graph tests."""

from collections.abc import Callable, Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage, ToolCall
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_core.utils.function_calling import convert_to_openai_tool
from pydantic import BaseModel, Field


class ScriptedChatModel(BaseChatModel):
    """Replies with `replies` in order, and records what each call was sent."""

    replies: list[AIMessage]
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
        return ChatResult(generations=[ChatGeneration(message=self.replies.pop(0))])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type[BaseModel] | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        formatted = [convert_to_openai_tool(tool) for tool in tools]
        return self.bind(tools=formatted, tool_choice=tool_choice, **kwargs)


def tool_call(name: str, call_id: str, **args: Any) -> ToolCall:
    return ToolCall(name=name, args=args, id=call_id, type="tool_call")


def tool_call_reply(*tool_calls: ToolCall) -> AIMessage:
    """A reply that asks for these tool calls."""
    return AIMessage(content="", tool_calls=list(tool_calls))
