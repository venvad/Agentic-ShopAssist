from decimal import Decimal

import pytest

from shopassist.domain.errors import Conflict, NotFound, NotPurchasable
from shopassist.domain.models import LineItem
from shopassist.services.cart_service import CartService
from tests.fakes.ports import FakeCartStore, FakeCatalog, make_product

EARBUDS = make_product("B0EAR00001", "Voltix Buds Pro", "49.99")
UNPRICED = make_product("B0NOP00001", "Voltix Mystery Box", price=None)
USER = "user:alice"


def _service() -> CartService:
    products = [EARBUDS, UNPRICED]
    return CartService(FakeCartStore(products), FakeCatalog(products))


async def test_adding_uses_the_catalog_price_and_totals_the_cart() -> None:
    cart = await _service().add(USER, [LineItem(EARBUDS.asin, 2)])

    assert [(i.asin, i.quantity, i.unit_price) for i in cart.items] == [
        (EARBUDS.asin, 2, Decimal("49.99"))
    ]
    assert cart.total == Decimal("99.98")


async def test_adding_a_product_already_in_the_cart_increases_its_quantity() -> None:
    service = _service()
    await service.add(USER, [LineItem(EARBUDS.asin, 2)])

    cart = await service.add(USER, [LineItem(EARBUDS.asin, 1), LineItem(EARBUDS.asin, 1)])

    assert cart.items[0].quantity == 4


async def test_more_than_20_of_one_product_is_refused() -> None:
    service = _service()
    await service.add(USER, [LineItem(EARBUDS.asin, 15)])

    with pytest.raises(Conflict, match="at most 20"):
        await service.add(USER, [LineItem(EARBUDS.asin, 6)])


async def test_unknown_and_unpriced_products_are_refused() -> None:
    service = _service()

    with pytest.raises(NotFound):
        await service.add(USER, [LineItem("B0MADEUP01", 1)])
    with pytest.raises(NotPurchasable):
        await service.add(USER, [LineItem(UNPRICED.asin, 1)])
    assert (await service.get(USER)).items == ()


async def test_removing_some_units_keeps_the_rest_and_too_many_removes_the_product() -> None:
    service = _service()
    await service.add(USER, [LineItem(EARBUDS.asin, 3)])

    reduced = await service.remove(USER, EARBUDS.asin, quantity=2)
    emptied = await service.remove(USER, EARBUDS.asin, quantity=5)

    assert [(i.asin, i.quantity) for i in reduced.items] == [(EARBUDS.asin, 1)]
    assert reduced.total == Decimal("49.99")
    assert emptied.items == ()


async def test_removing_a_product_not_in_the_cart_is_not_found() -> None:
    service = _service()
    await service.add(USER, [LineItem(EARBUDS.asin, 1)])

    assert (await service.remove(USER, EARBUDS.asin)).items == ()
    with pytest.raises(NotFound):
        await service.remove(USER, EARBUDS.asin)
