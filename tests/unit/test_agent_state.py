from shopassist.agents.state import merge_cap_20


def test_new_entries_are_added_as_most_recent() -> None:
    assert list(merge_cap_20({"a": "A", "b": "B"}, {"c": "C"})) == ["a", "b", "c"]


def test_a_resurfaced_product_moves_to_most_recent_with_its_new_label() -> None:
    merged = merge_cap_20({"a": "A", "b": "B"}, {"a": "A ($9.99)"})

    assert merged == {"b": "B", "a": "A ($9.99)"}
    assert list(merged) == ["b", "a"]


def test_the_21st_product_evicts_the_oldest() -> None:
    old = {f"asin{i:02}": "x" for i in range(20)}

    merged = merge_cap_20(old, {"new": "x"})

    assert len(merged) == 20
    assert "asin00" not in merged
    assert list(merged)[-1] == "new"
