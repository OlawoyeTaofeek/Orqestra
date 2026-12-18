"""Small tools most agents want: the time, arithmetic, an HTTP call to services you allow, and a typed final answer.

    tools=[
        oq.toolkit.current_time(timezone="Africa/Lagos"),
        oq.toolkit.calculator,
        oq.toolkit.http_request(allow=["api.open-meteo.com"]),
        oq.toolkit.finish(output_type=Plan),
    ]
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable, Mapping, Sequence
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

from orqestra.core.blocks import Citation
from orqestra.core.errors import ConfigurationError
from orqestra.toolkit._net import FetchError, check_url, new_client
from orqestra.toolkit._tool import ConfigurableTool
from orqestra.tools.decorator import FunctionTool, tool
from orqestra.tools.output import ToolOutput

__all__ = ["CalculationError", "calculate", "calculator", "current_time", "finish", "http_request"]


# ============================================================================
# CURRENT TIME
# ============================================================================


def _zone(name: str) -> Any:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

    try:
        return ZoneInfo(name)
    except ZoneInfoNotFoundError as exc:
        raise ValueError(f"Unknown time zone {name!r}: use a name such as 'Africa/Lagos', 'Africa/Nairobi' or 'Europe/London'.") from exc
    except ModuleNotFoundError as exc:  # Windows without time zone data
        raise ValueError("This computer has no time zone data: pip install tzdata.") from exc


def _make_current_time(*, timezone: str = "UTC", clock: Callable[[], datetime] | None = None, name: str = "current_time") -> FunctionTool[..., Any]:
    _zone(timezone)  # a wrong default fails here, not mid-run
    now = clock or (lambda: datetime.now(UTC))

    def current_time(timezone: str = timezone) -> dict[str, Any]:
        """The current date and time in a time zone.

        Args:
            timezone: An IANA time zone name, e.g. "Africa/Lagos", "Africa/Johannesburg", "America/New_York".
        """
        local = now().astimezone(_zone(timezone))

        return {
            "timezone": timezone,
            "iso": local.isoformat(timespec="seconds"),
            "date": local.strftime("%Y-%m-%d"),
            "time": local.strftime("%H:%M"),
            "weekday": local.strftime("%A"),
            "utc_offset": local.strftime("%z"),
        }

    return tool(current_time, name=name, timeout=5.0, tags=("toolkit",))


current_time = ConfigurableTool(_make_current_time, section="current_time")
"""The current time. Call it to set the default zone: ``current_time(timezone="Africa/Lagos")``."""


# ============================================================================
# CALCULATOR (no eval)
# ============================================================================


class CalculationError(ValueError):
    """The expression cannot be calculated. The message says why."""


_BINARY: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type[ast.unaryop], Callable[[Any], Any]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCTIONS: dict[str, Callable[..., Any]] = {
    "sqrt": math.sqrt, "log": math.log, "log10": math.log10, "log2": math.log2, "exp": math.exp,
    "sin": math.sin, "cos": math.cos, "tan": math.tan, "asin": math.asin, "acos": math.acos, "atan": math.atan,
    "abs": abs, "round": round, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil, "factorial": math.factorial,
}
_CONSTANTS = {"pi": math.pi, "e": math.e}


def calculate(expression: str) -> int | float:
    """Evaluate arithmetic safely: numbers, + - * / // % **, brackets, and a few math functions. Never runs code.

    Raises:
        CalculationError: Anything else, a division by zero, or a result too large to compute.
    """
    text = expression.strip().replace("^", "**").replace("×", "*").replace("÷", "/")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)  # thousands separators (1,250), not argument commas

    if not text or len(text) > 500:
        raise CalculationError("Give an expression of 1 to 500 characters.")

    try:
        tree = ast.parse(text, mode="eval")
    except SyntaxError as exc:
        raise CalculationError(f"{expression!r} is not an arithmetic expression.") from exc

    try:
        value = _evaluate(tree.body, depth=0)
    except ZeroDivisionError as exc:
        raise CalculationError("Division by zero.") from exc
    except (OverflowError, MemoryError) as exc:
        raise CalculationError("The result is too large.") from exc
    except (TypeError, ValueError) as exc:
        raise CalculationError(f"Cannot calculate that: {exc}.") from exc

    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return int(value)

    return value  # type: ignore[no-any-return]


def _evaluate(node: ast.AST, *, depth: int) -> Any:
    if depth > 50:
        raise CalculationError("The expression is nested too deeply.")

    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        return node.value

    if isinstance(node, ast.Name) and node.id in _CONSTANTS:
        return _CONSTANTS[node.id]

    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        left, right = _evaluate(node.left, depth=depth + 1), _evaluate(node.right, depth=depth + 1)

        if isinstance(node.op, ast.Pow) and (abs(right) > 1000 or (abs(left) > 1e6 and abs(right) > 50)):
            raise CalculationError("The power is too large to compute.")

        return _BINARY[type(node.op)](left, right)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
        return _UNARY[type(node.op)](_evaluate(node.operand, depth=depth + 1))

    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _FUNCTIONS and not node.keywords:
        arguments = [_evaluate(argument, depth=depth + 1) for argument in node.args]

        if node.func.id == "factorial" and arguments and arguments[0] > 500:
            raise CalculationError("factorial is limited to 500.")

        return _FUNCTIONS[node.func.id](*arguments)

    raise CalculationError(f"Only numbers, + - * / // % ** and {', '.join(sorted(_FUNCTIONS))} are allowed.")


@tool(name="calculator", timeout=5.0, tags=("toolkit",))
def calculator(expression: str) -> int | float:
    """Calculate an arithmetic expression exactly as written, e.g. "(25000 * 3) * 1.075" or "sqrt(2) * 10".

    Args:
        expression: Numbers with + - * / // % ** and brackets; functions sqrt, log, exp, sin, cos, round, min, max, abs.
    """
    return calculate(expression)


# ============================================================================
# HTTP REQUEST (allow-list)
# ============================================================================

_SAFE_METHODS = frozenset({"GET", "HEAD"})


def http_request(
    *,
    allow: Sequence[str],
    headers: Mapping[str, str] | None = None,
    allow_private: bool = False,
    max_chars: int = 10_000,
    approve_writes: bool = True,
    name: str = "http_request",
) -> FunctionTool[..., Any]:
    """A tool that calls HTTP APIs on the hosts in ``allow`` only.

    GET and HEAD need no approval. Any other method changes something, so it is marked as a side effect and needs a
    person's approval (the request shows the method, URL and body) unless ``approve_writes=False``.

    Args:
        allow: Host names the model may call, e.g. ``["api.example.com"]``. A leading ``*.`` allows subdomains.
        headers: Sent on every request (e.g. an API key). Never shown to the model.
        allow_private: Allow hosts in ``allow`` that are on a private network (your intranet).
        max_chars: The response text given to the model is cut here.
    """
    hosts = [host.strip().lower() for host in allow if host.strip()]

    if not hosts:
        raise ConfigurationError("http_request needs allow=[...] with at least one host name.")

    fixed = dict(headers or {})

    def allowed(url: str) -> bool:
        host = (urlsplit(url).hostname or "").lower()
        return any(host == h or (h.startswith("*.") and host.endswith(h[1:])) for h in hosts)

    def needs_person(arguments: Mapping[str, Any]) -> bool:
        return approve_writes and str(arguments.get("method", "GET")).upper() not in _SAFE_METHODS

    async def http_request(url: str, method: str = "GET", body: dict[str, Any] | list[Any] | None = None, query: dict[str, str] | None = None) -> ToolOutput:
        """Call an HTTP API and return its status and response.

        Args:
            url: The full https address. Only some hosts are allowed.
            method: GET to read; POST, PUT, PATCH or DELETE to change something (may need a person's approval).
            body: JSON to send with POST, PUT or PATCH.
            query: Query string parameters.
        """
        verb = method.upper()

        if verb not in ("GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"):
            raise FetchError(f"Method {method!r} is not supported.")

        if not allowed(url):
            raise FetchError(f"{urlsplit(url).hostname or url!r} is not an allowed host. Allowed: {', '.join(hosts)}.")

        await check_url(url, allow_private=allow_private)

        async with new_client() as http:
            response = await http.request(verb, url, json=body if verb not in _SAFE_METHODS else None, params=query, headers=fixed)

        try:
            content: Any = response.json()
        except ValueError:
            content = response.text[:max_chars]

        return ToolOutput(
            {"status": response.status_code, "content_type": response.headers.get("content-type", ""), "body": content},
            sources=[Citation(url=str(response.url))],
            untrusted=True,
        )

    return tool(
        http_request,
        name=name,
        timeout=30.0,
        needs_approval=needs_person,
        side_effects=True,  # it may be a write; GETs are still safe to retry because the executor retries only on errors
        max_result_chars=max_chars,
        tags=("toolkit", "web"),
    )


# ============================================================================
# FINISH (a typed final answer)
# ============================================================================


def finish(*, output_type: type[Any], name: str = "finish", description: str | None = None) -> FunctionTool[..., Any]:
    """A tool that ends the run with a validated ``output_type`` (for loops without ``Agent(output_type=...)``).

    The model calls it with the answer; a value that does not fit goes back to the model as an error to fix.
    """

    def finish_run(answer: Any) -> Any:
        return answer

    finish_run.__annotations__ = {"answer": output_type, "return": output_type}
    finish_run.output_type = output_type  # type: ignore[attr-defined]  # the agent's result.output takes this type
    finish_run.__doc__ = (description or "Give the final answer. Call this once, when the work is done.") + "\n\nArgs:\n    answer: The final answer."

    return tool(finish_run, name=name, ends_run=True, timeout=5.0, tags=("toolkit",))
