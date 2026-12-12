"""`GET /v1/cart`: the signed-in user's cart."""

from fastapi import APIRouter

from shopassist.agents.events import CartView
from shopassist.api.auth import CurrentUser
from shopassist.api.deps import Deps

router = APIRouter(prefix="/v1/cart", tags=["cart"])


@router.get("")
async def get_cart(user: CurrentUser, deps: Deps) -> CartView:
    return CartView.model_validate(await deps.carts.get(user), from_attributes=True)
