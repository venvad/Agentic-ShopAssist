"""The one place agents get chat models from (spec §9)."""

import os
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import openai
import yaml
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel, LanguageModelInput
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from pydantic import BaseModel

from shopassist.config import Settings
from shopassist.domain.errors import LLMUnavailableError

ChatRunnable = Runnable[LanguageModelInput, BaseMessage]
MODEL_GROUPS = ("router-fast", "agent-default", "agent-smart")
OFFLINE_ANSWER = (
    "Offline mode (LLM__FAKE=true): no model is connected. "
    "Set LLM__FAKE=false and the provider API keys to chat."
)


class LLMGateway:
    """Hands out the chat model for a model group, such as `agent-default`."""

    def __init__(self, models: Mapping[str, BaseChatModel]) -> None:
        self._models = dict(models)

    def chat(self, model_group: str) -> BaseChatModel:
        return self._models[model_group]


async def call_model(model: ChatRunnable, messages: Sequence[BaseMessage]) -> AIMessage:
    """Ask a chat model (usually with tools bound) for its reply.

    Raises:
        LLMUnavailableError: every deployment failed or is in cooldown. The router has already
            retried and fallen back by then; litellm's provider errors derive from
            `openai.OpenAIError`, and an all-in-cooldown group raises `RouterRateLimitError`
            (a `ValueError`).
    """
    try:
        reply = await model.ainvoke(list(messages))
    except openai.OpenAIError as exc:
        raise LLMUnavailableError(str(exc)) from exc
    except ValueError as exc:
        if type(exc).__name__ == "RouterRateLimitError":
            raise LLMUnavailableError(str(exc)) from exc
        raise
    return cast("AIMessage", reply)  # chat models always reply with an AIMessage


def create_gateway(settings: Settings) -> LLMGateway:
    """Build one LiteLLM router from `router.yaml` and a chat model for each group calls start in.

    Those are the groups that have fallbacks (`agent-default`, not `agent-default-claude`); the
    router moves to the fallback deployment on its own.
    """
    if settings.llm.fake:
        msg = "create_gateway builds real provider models; use offline_gateway() offline"
        raise ValueError(msg)
    settings.require_api_keys("OPENAI_API_KEY", "ANTHROPIC_API_KEY")
    config = yaml.safe_load(Path(settings.llm.router_config).read_text(encoding="utf-8"))
    api_keys = {"openai": settings.openai_api_key, "anthropic": settings.anthropic_api_key}
    for deployment in config["model_list"]:
        params = deployment["litellm_params"]
        # Keys come from Settings, so litellm never reads them from the environment itself.
        key = api_keys[params["model"].split("/", 1)[0]]
        params["api_key"] = key.get_secret_value() if key else None
    router_settings = config["router_settings"]
    groups = [group for fallback in router_settings["fallbacks"] for group in fallback]

    # litellm downloads its model price list from GitHub on import unless this is set. The list
    # bundled with the pinned version covers our models, so startup never waits on GitHub.
    os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "true")
    # Imported here rather than at the top so that importing this module stays side-effect free.
    from langchain_litellm import ChatLiteLLMRouter
    from litellm.router import Router

    router = Router(model_list=config["model_list"], **router_settings)
    return LLMGateway({group: ChatLiteLLMRouter(router=router, model=group) for group in groups})


def offline_gateway() -> LLMGateway:
    """Models for `LLM__FAKE=true`: every turn ends with `OFFLINE_ANSWER`, and no agent runs."""
    model = OfflineChatModel()
    return LLMGateway(dict.fromkeys(MODEL_GROUPS, model))


class OfflineChatModel(BaseChatModel):
    """Answers every message with `OFFLINE_ANSWER`, so the app runs end to end without keys."""

    @property
    def _llm_type(self) -> str:
        return "offline"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,  # what a binding adds, such as `tools`
    ) -> ChatResult:
        return ChatResult(generations=[ChatGeneration(message=AIMessage(OFFLINE_ANSWER))])

    def bind_tools(
        self,
        tools: Sequence[dict[str, Any] | type[BaseModel] | Callable[..., Any] | BaseTool],
        *,
        tool_choice: str | None = None,
        **kwargs: Any,
    ) -> Runnable[LanguageModelInput, AIMessage]:
        return self  # it never calls a tool, so it needs no tool definitions
