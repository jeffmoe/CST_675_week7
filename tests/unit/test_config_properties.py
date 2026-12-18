"""Property tests for config merging; marked slow because of the example count."""

from __future__ import annotations

from typing import Any

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from rl_inventory.config import apply_overrides, deep_merge

keys = st.text(alphabet="abcdef", min_size=1, max_size=3)
leaves = st.one_of(st.integers(), st.booleans(), st.none(), st.text(max_size=3))
trees: st.SearchStrategy[dict[str, Any]] = st.recursive(
    st.dictionaries(keys, leaves, max_size=3),
    lambda children: st.dictionaries(keys, st.one_of(leaves, children), max_size=3),
    max_leaves=10,
)


def _leaf_paths(tree: dict[str, Any], prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    paths: list[tuple[str, ...]] = []
    for key, value in tree.items():
        if isinstance(value, dict) and value:
            paths.extend(_leaf_paths(value, (*prefix, key)))
        else:
            paths.append((*prefix, key))
    return paths


def _get(tree: dict[str, Any], path: tuple[str, ...]) -> Any:
    node: Any = tree
    for key in path:
        node = node[key]
    return node


@pytest.mark.slow
@settings(max_examples=500, deadline=None)
@given(trees, trees)
def test_override_leaves_always_win(base: dict[str, Any], override: dict[str, Any]) -> None:
    merged = deep_merge(base, override)
    for path in _leaf_paths(override):
        value = _get(override, path)
        if value == {}:
            # An empty mapping merges into a mapping (keeping its keys) or replaces a leaf.
            assert isinstance(_get(merged, path), dict)
        else:
            assert _get(merged, path) == value


@pytest.mark.slow
@settings(max_examples=500, deadline=None)
@given(trees)
def test_merge_with_empty_is_identity(tree: dict[str, Any]) -> None:
    assert deep_merge(tree, {}) == tree
    assert deep_merge({}, tree) == tree


@pytest.mark.slow
@settings(max_examples=300, deadline=None)
@given(st.lists(st.integers(), min_size=1, max_size=5))
def test_last_dotted_override_wins(values: list[int]) -> None:
    result = apply_overrides({}, [f"a.b={v}" for v in values])
    assert result == {"a": {"b": values[-1]}}
