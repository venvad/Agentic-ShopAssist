"""The one place agents get chat models from (spec §9)."""

import os
from collections.abc import Mapping
from pathlib import Path

import yaml
from langchain_core.language_models import BaseChatModel

from shopassist.config import Settings


class LLMGateway:
    """Hands out the chat model for a model group, such as `agent-default`."""

    def __init__(self, models: Mapping[str, BaseChatModel]) -> None:
        self._models = dict(models)

    def chat(self, model_group: str) -> BaseChatModel:
        return self._models[model_group]


def create_gateway(settings: Settings) -> LLMGateway:
    """Build one LiteLLM router from `router.yaml` and a chat model for each group calls start in.

    Those are the groups that have fallbacks (`agent-default`, not `agent-default-claude`); the
    router moves to the fallback deployment on its own.
    """
    if settings.llm.fake:
        msg = "create_gateway builds real provider models; supply a fake LLMGateway offline"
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
