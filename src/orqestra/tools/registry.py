# src/orqestra/tools/registry.py
"""``Toolbox``: the named collection of tools an agent or executor works with.

>>> box = Toolbox(get_weather, send_sms)
>>> box.names()
['get_weather', 'send_sms']
>>> box.specs()                  # what the model is told about
>>> box.with_tags("read")        # a smaller toolbox: only tools tagged "read"
>>> box.without("send_sms")      # ... or everything except some tools

A ``Toolbox`` satisfies the ``ToolRegistry`` protocol, so anything that accepts a
registry accepts it. Names are unique: adding a second tool with the same name
raises unless ``replace=True`` is passed, because two tools sharing a name would
make the model's call ambiguous.
"""

from __future__ import annotations

import threading
from collections.abc import Iterator
from typing import Any

from orqestra.core.errors import ToolDefinitionError
from orqestra.core.protocols import Tool
from orqestra.core.types import ToolSpec
from orqestra.tools.decorator import ToolPolicy, ensure_tool

__all__ = ["Toolbox", "policy_of"]

_DEFAULT_POLICY = ToolPolicy()


def policy_of(tool: object) -> ToolPolicy:
    """The ``ToolPolicy`` of ``tool``, or the default policy for tools that declare none.

    ``FunctionTool`` carries one. Hand-written ``Tool`` classes and MCP tools may
    expose a ``policy`` attribute to opt in; otherwise they get the defaults
    (no retries, no approval, no side effects declared).
    """
    policy = getattr(tool, "policy", None)

    return policy if isinstance(policy, ToolPolicy) else _DEFAULT_POLICY


class Toolbox:
    """An ordered, name-unique collection of tools.

    Args:
        *tools: ``@oq.tool`` functions, ``Tool`` objects, other ``Toolbox`` instances
            (merged in) or plain functions (wrapped with the default policy).
    """

    def __init__(self, *tools: Any) -> None:
        self._tools: dict[str, Tool] = {}
        self._lock = threading.RLock()

        self.add(*tools)

    # ------------------------------------------------------------ building
    def add(self, *tools: Any, replace: bool = False) -> Toolbox:
        """Add tools. Returns ``self`` so calls chain.

        Raises:
            ToolDefinitionError: A name is already taken (and ``replace`` is false),
                or a value cannot be used as a tool.
        """
        for item in tools:
            if isinstance(item, Toolbox):
                self.add(*item, replace=replace)
                continue

            if isinstance(item, (list, tuple, set, frozenset)):
                self.add(*item, replace=replace)
                continue

            tool = ensure_tool(item)
            name = tool.spec.name

            with self._lock:
                if name in self._tools and not replace:
                    raise ToolDefinitionError(
                        f"A tool named '{name}' is already registered. Rename one, or pass replace=True to swap it."
                    )

                self._tools[name] = tool

        return self

    def remove(self, name: str) -> Tool:
        """Remove and return a tool.

        Raises:
            KeyError: No tool has that name.
        """
        with self._lock:
            try:
                return self._tools.pop(name)
            except KeyError:
                raise KeyError(f"No tool named '{name}'. Registered: {self.names()}") from None

    def copy(self) -> Toolbox:
        """A new toolbox with the same tools (the tools themselves are shared)."""
        box = Toolbox()

        with self._lock:
            box._tools = dict(self._tools)

        return box

    def merge(self, *others: Toolbox, replace: bool = False) -> Toolbox:
        """A new toolbox holding this one's tools and then ``others``'."""
        return self.copy().add(*others, replace=replace)

    # ----------------------------------------------------------- filtering
    def only(self, *names: str) -> Toolbox:
        """A new toolbox with just these tools, in the order given.

        Raises:
            KeyError: A name is not registered.
        """
        box = Toolbox()

        for name in names:
            tool = self.get(name)

            if tool is None:
                raise KeyError(f"No tool named '{name}'. Registered: {self.names()}")

            box._tools[name] = tool

        return box

    def without(self, *names: str) -> Toolbox:
        """A new toolbox without these tools (unknown names are ignored)."""
        skip = set(names)
        box = Toolbox()

        with self._lock:
            box._tools = {name: tool for name, tool in self._tools.items() if name not in skip}

        return box

    def with_tags(self, *tags: str, match: str = "any") -> Toolbox:
        """A new toolbox with the tools tagged with any (or, ``match="all"``, every) one of ``tags``.

        Raises:
            ValueError: ``match`` is not ``"any"`` or ``"all"``.
        """
        if match not in ("any", "all"):
            raise ValueError("match must be 'any' or 'all'.")

        wanted = set(tags)
        box = Toolbox()

        with self._lock:
            for name, tool in self._tools.items():
                have = set(policy_of(tool).tags)

                if (wanted <= have) if match == "all" else bool(wanted & have):
                    box._tools[name] = tool

        return box

    # -------------------------------------------------------------- reading
    def get(self, name: str) -> Tool | None:
        """The tool with this name, or ``None``."""
        return self._tools.get(name)

    def require(self, name: str) -> Tool:
        """The tool with this name.

        Raises:
            KeyError: No tool has that name.
        """
        tool = self._tools.get(name)

        if tool is None:
            raise KeyError(f"No tool named '{name}'. Registered: {self.names()}")

        return tool

    def names(self) -> list[str]:
        """Tool names in registration order."""
        with self._lock:
            return list(self._tools)

    def specs(self) -> list[ToolSpec]:
        """The ``ToolSpec`` of every tool, to pass as ``ChatRequest.tools``."""
        with self._lock:
            return [tool.spec for tool in self._tools.values()]

    def policy(self, name: str) -> ToolPolicy:
        """The policy of a registered tool (the default if it declares none).

        Raises:
            KeyError: No tool has that name.
        """
        return policy_of(self.require(name))

    def suggest(self, name: str, limit: int = 3) -> list[str]:
        """Registered names close to ``name`` (for "did you mean" messages)."""
        import difflib

        return difflib.get_close_matches(name, self.names(), n=limit, cutoff=0.5)

    # --------------------------------------------------------------- dunder
    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def __iter__(self) -> Iterator[Tool]:
        with self._lock:
            return iter(list(self._tools.values()))

    def __bool__(self) -> bool:
        return bool(self._tools)

    def __getitem__(self, name: str) -> Tool:
        return self.require(name)

    def __repr__(self) -> str:
        return f"Toolbox({self.names()})"

