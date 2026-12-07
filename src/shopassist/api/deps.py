"""What the routes use, built once by the composition root and kept on `app.state`."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Annotated, Literal
from uuid import UUID

from fastapi import Depends, Request

from shopassist.agents.context import RequestContext
from shopassist.agents.runner import AgentRunner
from shopassist.api.rate_limit import LoginRateLimiter
from shopassist.config import Settings
from shopassist.domain.ports import UserStore
from shopassist.services.cart_service import CartService
from shopassist.services.catalog_service import CatalogService
from shopassist.services.inventory_service import InventoryService
from shopassist.services.thread_service import ThreadService

# Sends a shopper's rating (1 up, 0 down) and comment for the turn with this trace ID.
type FeedbackRecorder = Callable[[UUID, Literal[0, 1] | None, str | None], Awaitable[None]]


@dataclass(frozen=True, slots=True)
class AppDeps:
    settings: Settings
    users: UserStore
    login_limiter: LoginRateLimiter
    threads: ThreadService
    catalog: CatalogService
    carts: CartService
    inventory: InventoryService
    runner: AgentRunner
    record_feedback: FeedbackRecorder | None = None  # None without LangSmith: feedback is dropped

    def request_context(self, user_id: str, thread_id: UUID) -> RequestContext:
        """Who is asking on which thread, as the agents and their tools see it."""
        return RequestContext(
            user_id=user_id,
            thread_id=str(thread_id),
            catalog=self.catalog,
            carts=self.carts,
            inventory=self.inventory,
        )


def get_deps(request: Request) -> AppDeps:
    deps: AppDeps = request.app.state.deps
    return deps


Deps = Annotated[AppDeps, Depends(get_deps)]
