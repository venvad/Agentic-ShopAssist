"""The services a tool needs for the current request."""

from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig

from shopassist.services.catalog_service import CatalogService

_CONFIG_KEY = "request_context"


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Kept in the run config, not graph state, so it's never checkpointed or shown to the model."""

    catalog: CatalogService

    def to_config(self) -> RunnableConfig:
        return {"configurable": {_CONFIG_KEY: self}}

    @staticmethod
    def from_config(config: RunnableConfig) -> RequestContext:
        context = config.get("configurable", {}).get(_CONFIG_KEY)
        if not isinstance(context, RequestContext):
            msg = f"the run config has no {_CONFIG_KEY!r}"
            raise TypeError(msg)
        return context
