"""A toolkit tool is ready to use as it is, and can be called to make a configured copy.

    tools=[oq.toolkit.web_search]                                   # the defaults (and llm.yml's toolkit: web_search:)
    tools=[oq.toolkit.web_search(backend="tavily", max_results=3)]  # configured

Keys are found in this order: the ``api_key=`` argument, then ``llm.yml`` (``toolkit: <tool>: api_key: ${VAR}``), then
the environment variable. ``api_key=oq.toolkit.PER_USER`` takes it from each run instead
(``RunContext(secrets=...)``), for apps where every customer brings their own key.
"""

from __future__ import annotations

import inspect
import os
from collections.abc import Callable, Iterable, Mapping
from typing import Any

from orqestra.core.errors import ConfigurationError
from orqestra.core.protocols import ToolContext
from orqestra.core.settings import ToolkitSettings, get_settings
from orqestra.core.types import ToolSpec
from orqestra.tools.decorator import FunctionTool, ToolPolicy
from orqestra.tools.output import run_of
from orqestra.llm.streaming import run_sync

__all__ = ["PER_USER", "ConfigurableTool", "Key", "configured", "find_key", "resolve_key"]


class _PerUser:
    """Marker: the key comes from each run's ``RunContext(secrets=...)``."""

    def __repr__(self) -> str:
        return "oq.toolkit.PER_USER"


PER_USER: Any = _PerUser()
"""``api_key=oq.toolkit.PER_USER``: no key at build time; each run supplies one through ``RunContext(secrets=...)``."""


class Key:
    """A service key. Never printed: its ``repr`` shows only the variable name."""

    __slots__ = ("_value", "variable")

    def __init__(self, value: str | None, variable: str) -> None:
        self._value = value
        self.variable = variable

    @property
    def per_user(self) -> bool:
        return self._value is None

    async def get(self, ctx: Any) -> str:
        """The key for this call: the run's own (``RunContext(secrets=...)``) first, else the configured one."""
        run = run_of(ctx)
        own = await run.secret(self.variable) if run is not None else None

        if own:
            return own

        if self._value:
            return self._value

        raise ConfigurationError(
            f"{self.variable} is not set for this run: the tool takes its key from RunContext(secrets=...), and this run "
            "has none for it."
        )

    def __repr__(self) -> str:
        return f"Key({self.variable}, {'per user' if self.per_user else '***'})"


def configured(*sections: str) -> ToolkitSettings | None:
    """The first ``toolkit:`` section of ``llm.yml`` that exists, among ``sections``."""
    settings = get_settings().toolkit

    for name in sections:
        if name in settings:
            return settings[name]

    return None


def find_key(given: Any, variable: str, *, what: str, sections: Iterable[str] = ()) -> Key:
    """The key from the argument, then ``llm.yml``, then the environment.

    Raises:
        ConfigurationError: None of them has it, naming the variable (``TAVILY_API_KEY is not set (backend="tavily")``).
    """
    if given is PER_USER:
        return Key(None, variable)

    if isinstance(given, str) and given.strip():
        return Key(given.strip(), variable)

    if given is not None and not isinstance(given, str):
        raise ConfigurationError(f"api_key for {what} must be a string or oq.toolkit.PER_USER.")

    names = tuple(sections)

    for name in names:
        entry = configured(name)
        value = entry.key() if entry is not None else None

        if value:
            return Key(value, variable)

    value = os.environ.get(variable, "").strip()

    if value:
        return Key(value, variable)

    where = f"llm.yml (toolkit: {names[0]}: api_key: ${{{variable}}}), " if names else ""

    raise ConfigurationError(
        f"{variable} is not set ({what}). Set the environment variable, {where}pass api_key=..., or pass "
        "api_key=oq.toolkit.PER_USER to take it from each run's RunContext(secrets=...)."
    )


def resolve_key(given: str | None, variable: str, *, what: str) -> str:
    """The key from the argument, else the environment, as text. Missing: ``ConfigurationError`` naming the variable."""
    key = find_key(given, variable, what=what)

    if key.per_user:  # pragma: no cover - resolve_key is never given PER_USER
        raise ConfigurationError(f"{what} needs a fixed key.")

    return key._value or ""


class ConfigurableTool:
    """A ``Tool`` built by ``factory`` from options. Calling it returns a new one with more options set.

    The options of ``llm.yml`` (``toolkit: <section>:``) fill in what the code does not set. A configured copy is built
    at once, so a missing key fails where it is configured, not in the middle of a run; the ready-made one is built
    the first time it is used.
    """

    __slots__ = ("_factory", "_options", "_section", "_tool")

    def __init__(
        self,
        factory: Callable[..., FunctionTool[..., Any]],
        options: Mapping[str, Any] | None = None,
        *,
        section: str | None = None,
        eager: bool = False,
    ) -> None:
        self._factory = factory
        self._options = dict(options or {})
        self._section = section
        self._tool: FunctionTool[..., Any] | None = None

        if eager:
            self._build()

    def _build(self) -> FunctionTool[..., Any]:
        if self._tool is None:
            accepted = inspect.signature(self._factory).parameters
            entry = configured(self._section) if self._section else None
            from_file = {k: v for k, v in (entry.given() if entry is not None else {}).items() if k in accepted}

            self._tool = self._factory(**{**from_file, **self._options})

        return self._tool

    def __call__(self, **options: Any) -> ConfigurableTool:
        return ConfigurableTool(self._factory, {**self._options, **options}, section=self._section, eager=True)

    @property
    def spec(self) -> ToolSpec:
        return self._build().spec

    @property
    def policy(self) -> ToolPolicy:
        return self._build().policy

    @property
    def name(self) -> str:
        return self.spec.name

    @property
    def description(self) -> str:
        return self.spec.description

    @property
    def options(self) -> dict[str, Any]:
        """The options this copy was made with in code."""
        return dict(self._options)

    async def invoke(self, arguments: Mapping[str, Any], context: ToolContext | None = None) -> Any:
        return await self._build().invoke(arguments, context)

    async def ainvoke(self, arguments: Mapping[str, Any], context: ToolContext | None = None) -> Any:
        """Call the tool yourself, outside an agent: ``await oq.toolkit.wikipedia.ainvoke({"query": "Lagos"})``."""
        return await self.invoke(arguments, context)

    def invoke_sync(self, arguments: Mapping[str, Any]) -> Any:
        """``ainvoke`` for scripts and notebooks."""
        return run_sync(self.invoke(arguments))

    def __repr__(self) -> str:
        shown = ", ".join(f"{key}={value!r}" for key, value in self._options.items() if "key" not in key)

        return f"oq.toolkit.{self._section or getattr(self._factory, '__name__', 'tool')}({shown})"
