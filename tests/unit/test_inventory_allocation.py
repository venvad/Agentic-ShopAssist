import pytest

from shopassist.domain.errors import InsufficientStock
from shopassist.domain.models import Allocation, LineItem
from shopassist.services.inventory_service import allocate

STOCK = {"B0EAR00001": {"wh-central": 4, "wh-east": 10, "wh-west": 4}}


def test_one_warehouse_fills_the_line_when_it_can() -> None:
    assert allocate([LineItem("B0EAR00001", 3)], STOCK) == [Allocation("wh-east", "B0EAR00001", 3)]


def test_a_large_line_is_split_starting_with_the_fullest_warehouse() -> None:
    assert allocate([LineItem("B0EAR00001", 13)], STOCK) == [
        Allocation("wh-east", "B0EAR00001", 10),
        Allocation("wh-central", "B0EAR00001", 3),
    ]


def test_ties_go_to_the_lower_warehouse_id() -> None:
    stock = {"B0EAR00001": {"wh-west": 5, "wh-central": 5}}

    assert allocate([LineItem("B0EAR00001", 2)], stock) == [
        Allocation("wh-central", "B0EAR00001", 2)
    ]


def test_a_line_that_cant_be_filled_raises_with_what_is_available() -> None:
    with pytest.raises(InsufficientStock) as raised:
        allocate([LineItem("B0EAR00001", 19)], STOCK)

    assert (raised.value.requested, raised.value.available) == (19, 18)


def test_unstocked_product_has_nothing_available() -> None:
    with pytest.raises(InsufficientStock, match="B0NOP00001: requested 1, available 0"):
        allocate([LineItem("B0NOP00001", 1)], STOCK)


def test_repeated_lines_merge_before_allocating() -> None:
    assert allocate([LineItem("B0EAR00001", 2), LineItem("B0EAR00001", 3)], STOCK) == [
        Allocation("wh-east", "B0EAR00001", 5)
    ]
    with pytest.raises(InsufficientStock) as raised:
        allocate([LineItem("B0EAR00001", 10), LineItem("B0EAR00001", 9)], STOCK)
    assert (raised.value.requested, raised.value.available) == (19, 18)
