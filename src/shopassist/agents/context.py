"""Who is asking, and the services the agents use for them."""

from dataclasses import dataclass

from langchain_core.runnables import RunnableConfig

from shopassist.services.cart_service import CartService
from shopassist.services.catalog_service import CatalogService
from shopassist.services.inventory_service import InventoryService

_CONFIG_KEY = "request_context"
RECURSION_LIMIT = 50  # a safety net; the step budgets end a turn long before this


@dataclass(frozen=True, slots=True)
class RequestContext:
    """Kept in the run config, not graph state, so it's never checkpointed or shown to the model.

    Tools take the user from here, never from their arguments, so the model can't act for
    another user.
    """

    user_id: str
    thread_id: str
    catalog: CatalogService
    carts: CartService
    inventory: InventoryService

    def to_config(self) -> RunnableConfig:
        """The run config for one graph run on this thread."""
        return {
            "configurable": {"thread_id": self.thread_id, _CONFIG_KEY: self},
            "recursion_limit": RECURSION_LIMIT,
        }

    @staticmethod
    def from_config(config: RunnableConfig) -> RequestContext:
        context = config.get("configurable", {}).get(_CONFIG_KEY)
        if not isinstance(context, RequestContext):
            msg = f"the run config has no {_CONFIG_KEY!r}"
            raise TypeError(msg)
        return context
