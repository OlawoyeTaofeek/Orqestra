# src/orqestra/tools/decorator.py
"""``@oq.tool``: turn a function into something a model can call.

    >>> @oq.tool
    ... def get_weather(city: str, unit: Literal["c", "f"] = "c") -> str:
    ...     '''Current weather for a city.
    ...
    ...     Args:
    ...         city: City name, e.g. "Lagos".
    ...     '''
    ...     return f"28 degrees in {city}"

    >>> get_weather("Lagos")                       # still an ordinary function
    '28 degrees in Lagos'
    >>> get_weather.spec                           # what the model is told
    >>> await get_weather.invoke({"city": "Lagos"})   # what an agent does with the model's arguments

With options::

    @oq.tool(name="send_sms", timeout=10, retries=2, side_effects=True, idempotent=True)
    async def send_sms(to: str, text: str, ctx: ToolContext) -> str:
        '''Text a customer.'''
        return await sms.send(to, text, idempotency_key=ctx.idempotency_key)

What ``@oq.tool`` returns
-------------------------
A ``FunctionTool``. It *is* callable exactly like the original function (same
signature, so editors still check your calls), and it satisfies the ``Tool``
protocol: ``.spec`` for the model and ``await .invoke(arguments, context)`` for the
runtime.

``invoke`` validates the arguments against the schema, runs the function (a sync
function runs in a worker thread so it cannot freeze the event loop), enforces the
tool's ``timeout`` and turns failures into typed errors:

* bad arguments: ``ToolArgumentsError``
* the function raised a ``ToolError`` or any other ``OrqestraError``: passed through unchanged
* it timed out (or raised a timeout, its own or a library's): ``ToolTimeoutError`` (retryable)
* anything else: ``ToolExecutionError`` with the original exception as ``raw_error``, retryable
  for a dropped connection or a busy or failing server (HTTP 429, 5xx)

Retries, approvals, parallelism and result formatting belong to the executor, which
reads the tool's ``policy``. A sync tool that times out keeps running in its thread
(Python cannot stop a thread), so give such tools their own client-side timeouts too.
"""

from __future__ import annotations

import asyncio
import inspect
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from typing import Any, Generic, ParamSpec, TypeVar, cast, overload

from orqestra.core.errors import (
    OrqestraError,
    ProviderTimeoutError,
    ToolDefinitionError,
    ToolError,
    ToolExecutionError,
    ToolTimeoutError,
    error_from_exception,
)
from orqestra.core.protocols import Tool, ToolContext
from orqestra.core.types import ToolSpec
from orqestra.tools.context import StandaloneToolContext
from orqestra.tools.effects import CheckFunction, KeyFunction, UndoFunction
from orqestra.tools.schema import ToolSchema, build_tool_schema

__all__ = [
    "FunctionTool",
    "ToolPolicy",
    "ensure_tool",
    "is_tool",
    "tool",
]

P = ParamSpec("P")
R = TypeVar("R")

ApprovalRule = bool | Callable[[Mapping[str, Any]], bool]


@dataclass(frozen=True, slots=True)
class ToolPolicy:
    """How the executor should treat a tool. Plain data; the decorator fills it in.

    Attributes:
        timeout: Seconds one execution may take (``None``: the executor's default).
        retries: Extra attempts after a retryable failure (``0``: none). Retryable means a
            timeout, a dropped connection, a busy or failing server (HTTP 429, 5xx), or a
            ``ToolExecutionError(..., retryable=True)`` raised by the tool. Other exceptions are
            treated as bugs and are not retried.
        retry_delay: Seconds before the first retry (the executor backs off from it).
        needs_approval: ``True`` to ask a human before every call, or a function of
            the validated arguments (``lambda args: args["amount"] > 100``).
        side_effects: The tool changes something outside the process (sends a message,
            charges a card). The executor never retries such a tool after it may have
            started unless it is also ``idempotent``.
        idempotent: Running it twice with the same ``ctx.idempotency_key`` has the same
            effect as running it once, so a retry is safe.
        check: For a side-effecting tool: looks up whether a call whose outcome is unknown
            really acted, and returns an ``Outcome`` (see ``orqestra.tools.effects``).
        undo: For a side-effecting tool: reverses one completed call (a refund for a charge).
        idempotency_key: For a side-effecting tool: makes the call's key from its arguments
            (``lambda a: f"refund:{a['order_id']}"``), so the action happens once even across
            different runs. Without it the key comes from the run, step, tool and arguments.
        parallel_safe: May run at the same time as other tool calls in one step.
        max_result_chars: Longest result sent back to the model (``None``: the executor's default).
        tags: Free-form labels for filtering and permissions.
        ends_run: A successful call ends the run: its result is the answer and the model is not asked again (a
            ``final_answer`` tool, or a handoff to another agent).
    """

    timeout: float | None = None
    retries: int = 0
    retry_delay: float = 0.5
    needs_approval: ApprovalRule = False
    side_effects: bool = False
    idempotent: bool = False
    parallel_safe: bool = True
    max_result_chars: int | None = None
    tags: tuple[str, ...] = ()
    check: CheckFunction | None = None
    undo: UndoFunction | None = None
    idempotency_key: KeyFunction | None = None
    ends_run: bool = False

    def __post_init__(self) -> None:
        for option in ("check", "undo", "idempotency_key"):
            value = getattr(self, option)

            if value is None:
                continue

            if not callable(value):
                raise ToolDefinitionError(f"A tool's {option} must be a function.")

            if not self.side_effects:
                raise ToolDefinitionError(
                    f"{option}= is for tools that change something outside the program: declare side_effects=True as well."
                )

        if self.timeout is not None and self.timeout <= 0:
            raise ToolDefinitionError("A tool's timeout must be positive.")

        if self.retries < 0:
            raise ToolDefinitionError("A tool's retries cannot be negative.")

        if self.retry_delay < 0:
            raise ToolDefinitionError("A tool's retry_delay cannot be negative.")

        if self.max_result_chars is not None and self.max_result_chars < 1:
            raise ToolDefinitionError("max_result_chars must be at least 1.")

    def requires_approval(self, arguments: Mapping[str, Any]) -> bool:
        """Whether a call with these (validated) arguments needs a human's approval."""
        rule = self.needs_approval

        return bool(rule(arguments)) if callable(rule) else bool(rule)

    @property
    def safe_to_retry(self) -> bool:
        """Whether the executor may re-run the tool after an uncertain failure."""
        return not self.side_effects or self.idempotent


def failure_from_exception(exc: Exception, tool_name: str) -> ToolError:
    """The ``ToolError`` for an exception a tool raised.

    Dropped connections, HTTP statuses and library timeouts (httpx, aiohttp, vendor SDKs) are recognised, so a tool
    that raises them is retried, or reported as "outcome unknown", exactly as if it had raised the builtin errors.
    Anything unrecognised is treated as a bug in the tool and is not retryable.
    """
    if isinstance(exc, TimeoutError):
        return ToolTimeoutError(f"Tool '{tool_name}' timed out.", tool_name=tool_name, raw_error=exc)

    cause = error_from_exception(exc)

    if isinstance(cause, ProviderTimeoutError):
        return ToolTimeoutError(f"Tool '{tool_name}' timed out: {exc}", tool_name=tool_name, raw_error=exc)

    detail = str(exc) if isinstance(exc, OrqestraError) else f"{type(exc).__name__}: {exc}"

    return ToolExecutionError(
        f"Tool '{tool_name}' failed: {detail}", tool_name=tool_name, retryable=cause.retryable, raw_error=exc
    )


class FunctionTool(Generic[P, R]):
    """A function plus everything the runtime needs to offer it to a model and run it.

    Calling it calls the function. See the module docstring.
    """

    __slots__ = ("__dict__", "_spec", "fn", "policy", "run_sync_in_thread", "schema")

    __name__: str
    __qualname__: str
    __wrapped__: Callable[P, R]

    def __init__(
        self,
        fn: Callable[P, R],
        schema: ToolSchema,
        policy: ToolPolicy | None = None,
        *,
        run_sync_in_thread: bool = True,
    ) -> None:
        self.fn = fn
        self.schema = schema
        self.policy = policy or ToolPolicy()
        self.run_sync_in_thread = run_sync_in_thread
        self._spec: ToolSpec | None = None

        # Look like the wrapped function to editors, help() and introspection.
        for attribute in ("__module__", "__name__", "__qualname__", "__doc__", "__annotations__"):
            try:
                setattr(self, attribute, getattr(fn, attribute))
            except AttributeError:
                continue

        self.__wrapped__ = fn

    # ------------------------------------------------------------ identity
    @property
    def name(self) -> str:
        return self.schema.name

    @property
    def description(self) -> str:
        return self.schema.description

    @property
    def spec(self) -> ToolSpec:
        """The provider-neutral definition sent to the model (built once)."""
        if self._spec is None:
            self._spec = self.schema.spec()

        return self._spec

    @property
    def is_async(self) -> bool:
        return _is_async(self.fn)

    def with_policy(self, **changes: Any) -> FunctionTool[P, R]:
        """A copy with some policy fields changed, e.g. ``search.with_policy(timeout=5)``."""
        return FunctionTool(
            self.fn, self.schema, replace(self.policy, **changes), run_sync_in_thread=self.run_sync_in_thread
        )

    # ------------------------------------------------------------- calling
    def __call__(self, *args: P.args, **kwargs: P.kwargs) -> R:
        return self.fn(*args, **kwargs)

    async def invoke(self, arguments: Mapping[str, Any], context: ToolContext | None = None) -> Any:
        """Validate ``arguments`` and run the tool. See the module docstring for the error rules.

        Raises:
            ToolArgumentsError: The arguments do not fit the schema.
            ToolTimeoutError: The tool took longer than ``policy.timeout``.
            ToolExecutionError: The function raised an unexpected exception.
            ToolError: Whatever the function itself raised (``ToolFatalError`` ...).
        """
        if context is None and self.schema.context_param is not None:
            context = StandaloneToolContext(self.name, arguments)

        kwargs = self.schema.bind(arguments, context)
        timeout = self.policy.timeout

        try:
            if timeout is None:
                return await self._run(kwargs)

            return await asyncio.wait_for(self._run(kwargs), timeout)
        except ToolError as exc:
            if not exc.tool_name:
                exc.tool_name = self.name

            raise
        except OrqestraError:
            raise
        except TimeoutError as exc:
            limit = f" after {timeout} seconds" if timeout is not None else ""

            raise ToolTimeoutError(
                f"Tool '{self.name}' timed out{limit}.", tool_name=self.name, timeout=timeout, raw_error=exc
            ) from exc
        except Exception as exc:
            raise failure_from_exception(exc, self.name) from exc

    async def _run(self, kwargs: dict[str, Any]) -> Any:
        fn = cast("Callable[..., Any]", self.fn)

        if self.is_async:
            return await fn(**kwargs)

        if self.run_sync_in_thread:
            result = await asyncio.to_thread(fn, **kwargs)
        else:
            result = fn(**kwargs)

        return await result if inspect.isawaitable(result) else result  # a sync wrapper around a coroutine

    def __repr__(self) -> str:
        return f"FunctionTool(name={self.name!r}, parameters={list(self.schema.parameter_names)})"


def _is_async(fn: Callable[..., Any]) -> bool:
    target: Any = fn

    while hasattr(target, "func"):  # functools.partial
        target = target.func

    return inspect.iscoroutinefunction(target) or inspect.iscoroutinefunction(getattr(target, "__call__", None))  # noqa: B004


# ============================================================================
# THE DECORATOR
# ============================================================================


def _build(
    fn: Callable[P, R],
    *,
    name: str | None,
    description: str | None,
    strict: bool,
    timeout: float | None,
    retries: int,
    retry_delay: float,
    needs_approval: ApprovalRule,
    side_effects: bool,
    idempotent: bool,
    parallel_safe: bool,
    max_result_chars: int | None,
    tags: Collection[str],
    allow_extra: bool,
    run_sync_in_thread: bool,
    check: CheckFunction | None,
    undo: UndoFunction | None,
    idempotency_key: KeyFunction | None,
    ends_run: bool,
) -> FunctionTool[P, R]:
    if isinstance(fn, FunctionTool):
        raise ToolDefinitionError(f"'{fn.name}' is already a tool. Use .with_policy(...) to change its policy.")

    schema = build_tool_schema(fn, name=name, description=description, strict=strict, allow_extra=allow_extra)
    policy = ToolPolicy(
        timeout=timeout,
        retries=retries,
        retry_delay=retry_delay,
        needs_approval=needs_approval,
        side_effects=side_effects,
        idempotent=idempotent,
        parallel_safe=parallel_safe,
        max_result_chars=max_result_chars,
        tags=tuple(tags),
        check=check,
        undo=undo,
        idempotency_key=idempotency_key,
        ends_run=ends_run,
    )

    return FunctionTool(fn, schema, policy, run_sync_in_thread=run_sync_in_thread)


@overload
def tool(fn: Callable[P, R], /) -> FunctionTool[P, R]: ...


@overload
def tool(
    *,
    name: str | None = ...,
    description: str | None = ...,
    strict: bool = ...,
    timeout: float | None = ...,
    retries: int = ...,
    retry_delay: float = ...,
    needs_approval: ApprovalRule = ...,
    side_effects: bool = ...,
    idempotent: bool = ...,
    parallel_safe: bool = ...,
    max_result_chars: int | None = ...,
    tags: Collection[str] = ...,
    allow_extra: bool = ...,
    run_sync_in_thread: bool = ...,
    check: CheckFunction | None = ...,
    undo: UndoFunction | None = ...,
    idempotency_key: KeyFunction | None = ...,
    ends_run: bool = ...,
) -> Callable[[Callable[P, R]], FunctionTool[P, R]]: ...


@overload
def tool(
    fn: Callable[P, R],
    /,
    *,
    name: str | None = ...,
    description: str | None = ...,
    strict: bool = ...,
    timeout: float | None = ...,
    retries: int = ...,
    retry_delay: float = ...,
    needs_approval: ApprovalRule = ...,
    side_effects: bool = ...,
    idempotent: bool = ...,
    parallel_safe: bool = ...,
    max_result_chars: int | None = ...,
    tags: Collection[str] = ...,
    allow_extra: bool = ...,
    run_sync_in_thread: bool = ...,
    check: CheckFunction | None = ...,
    undo: UndoFunction | None = ...,
    idempotency_key: KeyFunction | None = ...,
    ends_run: bool = ...,
) -> FunctionTool[P, R]: ...


def tool(
    fn: Callable[P, R] | None = None,
    /,
    *,
    name: str | None = None,
    description: str | None = None,
    strict: bool = False,
    timeout: float | None = None,
    retries: int = 0,
    retry_delay: float = 0.5,
    needs_approval: ApprovalRule = False,
    side_effects: bool = False,
    idempotent: bool = False,
    parallel_safe: bool = True,
    max_result_chars: int | None = None,
    tags: Collection[str] = (),
    allow_extra: bool = False,
    run_sync_in_thread: bool = True,
    check: CheckFunction | None = None,
    undo: UndoFunction | None = None,
    idempotency_key: KeyFunction | None = None,
    ends_run: bool = False,
) -> Any:
    """Turn a Python function into a tool a model can call.

    The function's name, type hints and docstring become the tool's name, argument schema and description, so
    write the docstring for the model: say what the tool does and when to use it. Before the function runs,
    the model's arguments are checked against the type hints; a bad call goes back to the model as an error it
    can fix. Sync and async functions both work.

    Use it bare (``@oq.tool``) or with options (``@oq.tool(timeout=10)``). A parameter typed
    ``ctx: oq.ToolContext`` is filled in by Orqestra and never shown to the model: it carries the run id, the
    idempotency key and your own objects (``ctx.deps``).

    **Tools that change things.** Mark a tool that acts outside your program (a payment, a refund, an SMS)
    with ``side_effects=True``. It then runs once per call, even when a run is retried or resumed; a repeat
    gets the first result back. When it is not certain whether it acted (a timeout after sending), Orqestra
    asks your ``check`` function instead of guessing, and without one stops with
    ``ToolOutcomeUnknownError``.

    Args:
        name: Tool name (default: the function's name).
        description: What the tool does, for the model (default: the docstring's text).
        strict: Send the schema in providers' strict structured mode.
        timeout: Seconds one execution may take.
        retries: Extra attempts after a retryable failure.
        retry_delay: Seconds before the first retry.
        needs_approval: ``True``, or a function of the arguments, to ask a human first.
        side_effects: The tool changes something outside the process.
        idempotent: A repeat with the same ``ctx.idempotency_key`` has no extra effect,
            which makes retrying a side-effecting tool safe.
        parallel_safe: May run alongside other calls in the same step.
        max_result_chars: Longest result sent back to the model.
        tags: Free-form labels.
        allow_extra: Ignore arguments the schema does not list instead of refusing them.
        run_sync_in_thread: Run a sync function in a worker thread (the default). Turn off
            for a tool that must run on the event loop's thread.
        check: With ``side_effects``: a function that looks up whether a call whose outcome is
            unknown really acted (a payment by its idempotency key) and returns an ``Outcome``.
        undo: With ``side_effects``: a function that reverses one completed call (a refund).
        idempotency_key: With ``side_effects``: a function of the arguments giving a business key
            (``lambda a: f"refund:{a['order_id']}"``), so the action happens once across all runs.
        ends_run: A successful call ends the run: its result is the answer, and the model is not asked again.

    Returns:
        A ``FunctionTool``. It can still be called as the plain function, and ``tool.spec`` shows what the
        model is sent.

    Raises:
        ToolDefinitionError: The function cannot be a tool (see ``orqestra.tools.schema``),
            or an option is invalid. Raised here, when the tool is declared.

    Example:
        ```python
        import orqestra as oq


        @oq.tool
        def get_price(item: str) -> int:
            \"\"\"Today's price of an item at the market, in naira.\"\"\"
            return {"rice": 85000, "beans": 60000}.get(item.lower(), 0)


        agent = oq.Agent("openai:gpt-4o-mini", tools=[get_price])
        print(agent.run("How much are 2 bags of rice?").output)
        ```

        Options, an async function, and a payment that happens once:

        ```python
        @oq.tool(timeout=10, retries=2, max_result_chars=4000, tags=["orders"])
        async def track_parcel(tracking_id: str) -> dict:
            \"\"\"Where a parcel is now.\"\"\"
            return {"tracking_id": tracking_id, "city": "Ibadan"}


        @oq.tool(side_effects=True, needs_approval=True)
        def refund(order_id: str, amount_ngn: int, ctx: oq.ToolContext) -> str:
            \"\"\"Refund money to the customer.\"\"\"
            # Send ctx.idempotency_key to the payment provider, so it refuses a repeat too.
            return f"refunded NGN {amount_ngn} for {order_id}"
        ```
    """
    options: dict[str, Any] = {
        "name": name,
        "description": description,
        "strict": strict,
        "timeout": timeout,
        "retries": retries,
        "retry_delay": retry_delay,
        "needs_approval": needs_approval,
        "side_effects": side_effects,
        "idempotent": idempotent,
        "parallel_safe": parallel_safe,
        "max_result_chars": max_result_chars,
        "tags": tags,
        "allow_extra": allow_extra,
        "run_sync_in_thread": run_sync_in_thread,
        "check": check,
        "undo": undo,
        "idempotency_key": idempotency_key,
        "ends_run": ends_run,
    }

    if fn is not None:
        return _build(fn, **options)

    def decorate(target: Callable[P, R]) -> FunctionTool[P, R]:
        return _build(target, **options)

    return decorate


# ============================================================================
# HELPERS
# ============================================================================


def is_tool(obj: object) -> bool:
    """Whether ``obj`` can be offered to a model as it is (a ``FunctionTool`` or any ``Tool``)."""
    return isinstance(obj, (FunctionTool, Tool))


def ensure_tool(obj: Any) -> Tool:
    """Return ``obj`` as a ``Tool``, wrapping a plain function if needed.

    Accepts a ``FunctionTool``, any object implementing the ``Tool`` protocol, or a
    plain function (wrapped with the default policy, as if decorated with ``@tool``).

    Raises:
        ToolDefinitionError: The value is none of these, or the function cannot be a tool.
    """
    if isinstance(obj, FunctionTool):
        return cast("Tool", obj)

    if isinstance(obj, Tool):
        return obj

    if callable(obj):
        return cast("Tool", tool(obj))

    raise ToolDefinitionError(
        f"Cannot use {type(obj).__name__} as a tool. Pass an @oq.tool function, a plain function or a Tool object."
    )


