import subprocess
import sys

from shopassist.ingestion.seed_inventory import MAX_ON_HAND, WAREHOUSES, on_hand, stock_levels


def test_on_hand_is_the_same_in_another_process() -> None:
    script = (
        "from shopassist.ingestion.seed_inventory import on_hand\n"
        "print(on_hand('B0FIX00001', 'wh-east'))"
    )
    result = subprocess.run(  # noqa: S603 - fixed interpreter and script
        [sys.executable, "-c", script], capture_output=True, text=True, check=True
    )

    assert int(result.stdout) == on_hand("B0FIX00001", "wh-east")


def test_on_hand_stays_in_range_and_varies() -> None:
    values = {on_hand(f"B0FIX{n:05d}", "wh-west") for n in range(200)}

    assert values <= set(range(MAX_ON_HAND + 1))
    assert len(values) > 10


def test_stock_levels_cover_every_warehouse() -> None:
    levels = stock_levels(["B0A", "B0B"])

    assert len(levels) == 2 * len(WAREHOUSES)
    assert {level.warehouse_id for level in levels} == {"wh-east", "wh-central", "wh-west"}
