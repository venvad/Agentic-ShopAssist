"""`GET /v1/cart`: the signed-in user's cart and active stock reservations."""

from fastapi import APIRouter

from shopassist.agents.events import CartView, ReservationView
from shopassist.api.auth import CurrentUser
from shopassist.api.deps import Deps

router = APIRouter(prefix="/v1/cart", tags=["cart"])


@router.get("")
async def get_cart(user: CurrentUser, deps: Deps) -> CartView:
    cart = await deps.carts.get(user)
    holds = await deps.inventory.list_reservations(user)
    products = (
        await deps.catalog.get_many(list(dict.fromkeys(h.asin for h in holds))) if holds else {}
    )
    return CartView.model_validate(cart, from_attributes=True).model_copy(
        update={
            "reservations": [
                ReservationView(
                    asin=h.asin,
                    title=products[h.asin].title if h.asin in products else h.asin,
                    quantity=h.quantity,
                    warehouse_id=h.warehouse_id,
                    expires_at=h.expires_at,
                )
                for h in holds
            ]
        }
    )
