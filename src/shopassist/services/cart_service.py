"""The shopper's cart. Prices always come from the catalog."""

from collections.abc import Mapping, Sequence
from decimal import Decimal

from shopassist.domain.errors import Conflict, InsufficientStock, NotFound, NotPurchasable
from shopassist.domain.models import Cart, LineItem, quantities
from shopassist.domain.ports import CartStore, CatalogReader, InventoryStore

MAX_QUANTITY = 20  # per product, as the cart_items CHECK constraint allows


class CartService:
    def __init__(self, carts: CartStore, catalog: CatalogReader, inventory: InventoryStore) -> None:
        self._carts = carts
        self._catalog = catalog
        self._inventory = inventory

    async def get(self, user_id: str) -> Cart:
        return await self._carts.get(user_id)

    async def add(
        self,
        user_id: str,
        items: Sequence[LineItem],
        *,
        idempotency_key: str | None = None,
        approved_prices: Mapping[str, Decimal | None] | None = None,
    ) -> Cart:
        """Add products at their catalog price; a product already in the cart adds to its quantity.

        Raises:
            NotFound: an ASIN isn't in the catalog.
            NotPurchasable: a product has no price.
            Conflict: the price, quantity limit or operation key conflicts with this addition.
            InsufficientStock: the cart would hold more units than all warehouses have available.
        """
        requested = quantities(items)
        products = await self._catalog.get_many(list(requested))
        in_cart = {item.asin: item.quantity for item in (await self._carts.get(user_id)).items}
        # Check after reading the cart so a retry sees the receipt for any units just read.
        if idempotency_key and await self._carts.was_added(user_id, idempotency_key, requested):
            return await self._carts.get(user_id)
        # The shopper's own reservations are units they hold, so they don't block their cart.
        stock = await self._inventory.get_availability(list(requested), excluding_user=user_id)
        for asin, quantity in requested.items():
            product = products.get(asin)
            if product is None:
                msg = f"{asin} is not in the catalog"
                raise NotFound(msg)
            if product.price is None:
                msg = f"{product.title} has no price and can't be bought"
                raise NotPurchasable(msg)
            if in_cart.get(asin, 0) + quantity > MAX_QUANTITY:
                msg = f"the cart can hold at most {MAX_QUANTITY} of {product.title}"
                raise Conflict(msg)
            # A plain read, with no hold: a cart isn't a promise of stock, so two shoppers may
            # both add the last unit. It stops carts that could never be filled.
            available = sum(stock.get(asin, {}).values()) - in_cart.get(asin, 0)
            if quantity > available:
                raise InsufficientStock(asin, quantity, max(available, 0))
        prices = {
            asin: product.price for asin, product in products.items() if product.price is not None
        }
        if approved_prices is not None and prices != approved_prices:
            msg = "Prices changed. Request fresh approval."
            raise Conflict(msg)
        lines = [LineItem(asin, quantity) for asin, quantity in requested.items()]
        await self._carts.add(user_id, lines, prices, idempotency_key)
        return await self._carts.get(user_id)

    async def remove(self, user_id: str, asin: str, quantity: int | None = None) -> Cart:
        """Remove some units of a product, or all of them when `quantity` is None or covers
        what the cart holds. Raises `NotFound` if the product isn't in the cart.
        """
        if not await self._carts.remove(user_id, asin, quantity):
            msg = f"{asin} is not in the cart"
            raise NotFound(msg)
        return await self._carts.get(user_id)
