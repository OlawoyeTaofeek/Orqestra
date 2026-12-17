# tests/unit/tools/test_registry.py
"""Tests for orqestra.tools.registry."""

from __future__ import annotations

import pytest

import orqestra as oq
from orqestra.core.errors import ToolDefinitionError
from orqestra.core.protocols import ToolRegistry
from orqestra.tools import Toolbox, policy_of, tool


@tool(tags=["read"])
def lookup(query: str) -> str:
    """Look something up."""
    return query


@tool(tags=["read", "slow"])
def fetch(url: str) -> str:
    """Fetch a page."""
    return url


@tool(side_effects=True, tags=["write"])
def send(to: str) -> str:
    """Send a message."""
    return to


def plain(x: int) -> int:
    """A plain function."""
    return x


def test_builds_from_tools_functions_and_toolboxes() -> None:
    box = Toolbox(lookup, plain, Toolbox(fetch))

    assert box.names() == ["lookup", "plain", "fetch"]
    assert len(box) == 3
    assert "lookup" in box and "nope" not in box
    assert [s.name for s in box.specs()] == ["lookup", "plain", "fetch"]


def test_satisfies_registry_protocol() -> None:
    assert isinstance(Toolbox(lookup), ToolRegistry)


def test_duplicate_names_raise_unless_replace() -> None:
    box = Toolbox(lookup)

    with pytest.raises(ToolDefinitionError, match="already registered"):
        box.add(lookup)

    box.add(lookup, replace=True)
    assert len(box) == 1


def test_remove_and_require() -> None:
    box = Toolbox(lookup, fetch)

    assert box.remove("fetch").spec.name == "fetch"
    assert box.names() == ["lookup"]

    with pytest.raises(KeyError, match="No tool named 'fetch'"):
        box.require("fetch")

    with pytest.raises(KeyError):
        box.remove("fetch")


def test_filtering_returns_new_toolboxes() -> None:
    box = Toolbox(lookup, fetch, send)

    assert box.with_tags("read").names() == ["lookup", "fetch"]
    assert box.with_tags("read", "slow", match="all").names() == ["fetch"]
    assert box.without("send", "ghost").names() == ["lookup", "fetch"]
    assert box.only("send", "lookup").names() == ["send", "lookup"]
    assert box.names() == ["lookup", "fetch", "send"]  # unchanged

    with pytest.raises(KeyError):
        box.only("ghost")

    with pytest.raises(ValueError, match="match"):
        box.with_tags("read", match="some")


def test_copy_and_merge_do_not_share_membership() -> None:
    a = Toolbox(lookup)
    b = a.copy().add(fetch)

    assert a.names() == ["lookup"] and b.names() == ["lookup", "fetch"]
    assert a.merge(Toolbox(send)).names() == ["lookup", "send"]


def test_policy_of_defaults_for_foreign_tools() -> None:
    assert policy_of(send).side_effects is True
    assert policy_of(object()).retries == 0
    assert Toolbox(send).policy("send").side_effects is True


def test_suggest_and_iter() -> None:
    box = Toolbox(lookup, fetch)

    assert box.suggest("lokup") == ["lookup"]
    assert [t.spec.name for t in box] == ["lookup", "fetch"]
    assert bool(Toolbox()) is False
    assert box["lookup"].spec.name == "lookup"
    assert "lookup" in repr(box)


def test_exported_at_top_level() -> None:
    assert oq.tools.Toolbox is Toolbox
