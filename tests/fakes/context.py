"""A `RequestContext` whose services run on the in-memory fakes."""

from shopassist.agents.context import RequestContext
from shopassist.domain.ports import Reranker
from shopassist.retrieval.rerank import NoopReranker
from shopassist.services.cart_service import CartService
from shopassist.services.catalog_service import CatalogService
from shopassist.services.inventory_service import InventoryService
from tests.fakes.ports import FakeCartStore, FakeCatalog, FakeIndex, FakeInventoryStore


def fake_context(
    index: FakeIndex,
    catalog: FakeCatalog,
    carts: FakeCartStore | None = None,
    inventory: FakeInventoryStore | None = None,
    thread_id: str = "thread-1",
    reranker: Reranker | None = None,
) -> RequestContext:
    products = list(catalog.products.values())
    # Unless a test brings its own stock, every product is plentiful, so carts never run short.
    stock = inventory or FakeInventoryStore({p.asin: {"wh-east": 100} for p in products})
    return RequestContext(
        user_id="user:alice",
        thread_id=thread_id,
        catalog=CatalogService(index, catalog, reranker or NoopReranker()),
        carts=CartService(carts or FakeCartStore(products), catalog, stock),
        inventory=InventoryService(stock),
    )
