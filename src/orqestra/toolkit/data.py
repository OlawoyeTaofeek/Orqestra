"""Questions about JSON and CSV files in one folder, answered without loading them into the model's context.

    tools=[oq.toolkit.json_query]                        # files in the current folder
    tools=[oq.toolkit.csv_query(folder="./data")]        # files in ./data

``json_query`` takes a path expression:

    orders[0].total                 one value
    orders[*].customer.name         a field of every item
    orders[?status == 'paid']       items that match (==, !=, >, >=, <, <=, contains)
    orders[?total > 5000].id        ... and a field of each

``csv_query`` filters, groups and adds up rows: ``where=["city = Lagos", "amount > 1000"]``, ``group_by="city"``,
``aggregate=["sum:amount", "count"]``, ``order_by="-sum_amount"``. Numbers in the file ("12,500", "₦3,000") are read as
numbers. Both are read-only, stay inside their folder (like the file tools), and cap what they return.
"""

from __future__ import annotations

import csv
import io
import json
import os
import re
from collections.abc import Callable, Iterable
from typing import Any

from orqestra.toolkit._tool import ConfigurableTool
from orqestra.toolkit.files import FileToolError, _Folder, _text
from orqestra.tools.decorator import FunctionTool, tool

__all__ = ["QueryError", "csv_query", "json_query", "query_json"]

_MAX_CHARS = 20_000


class QueryError(FileToolError):
    """The query could not be understood or answered. The message is written for the model to read."""


# ============================================================================
# JSON
# ============================================================================

_STEP = re.compile(r"\s*(?:\.?([A-Za-z_][\w-]*)|\[\s*(-?\d+|\*)\s*\]|\[\?\s*([^\]]+?)\s*\])")
_FILTER = re.compile(r"^([\w.-]+)\s*(==|!=|>=|<=|>|<|contains)\s*(.+)$")
_MISSING = object()


def query_json(data: Any, expression: str) -> Any:
    """Apply a path expression (see the module docstring) to parsed JSON.

    Raises:
        QueryError: The expression is malformed, or a step does not fit the data.
    """
    text = expression.strip().lstrip("$").strip()
    position, values, spread = 0, [data], False

    while position < len(text):
        match = _STEP.match(text, position)

        if match is None or match.end() == position:
            raise QueryError(f"Cannot read the query at {text[position:]!r}. Use a.b, a[0], a[*] or a[?field == 'x'].")

        position = match.end()
        name, index, condition = match.groups()

        if name is not None:
            found = [value.get(name, _MISSING) if isinstance(value, dict) else _MISSING for value in values]
            values = [value for value in found if value is not _MISSING]

            if not spread and not values:
                raise QueryError(f"No field {name!r} here. Fields: {_fields(found, data)}")
        elif index == "*":
            values, spread = [item for value in values if isinstance(value, list) for item in value], True
        elif index is not None:
            position_in_list = int(index)
            values = [value[position_in_list] for value in values if isinstance(value, list) and -len(value) <= position_in_list < len(value)]

            if not values and not spread:
                raise QueryError(f"No item [{index}]: the list is shorter, or this is not a list.")
        else:
            test = _condition(condition)
            values = [item for value in values for item in (value if isinstance(value, list) else [value]) if test(item)]
            spread = True

    return values if spread else values[0]


def _fields(found: list[Any], data: Any) -> str:
    sample = data if isinstance(data, dict) else None

    return ", ".join(sorted(sample)[:30]) if sample else "(this value is not an object)"


def _condition(text: str) -> Callable[[Any], bool]:
    match = _FILTER.match(text)

    if match is None:
        raise QueryError(f"Cannot read the filter {text!r}. Use [?field == 'x'], [?n > 5] or [?name contains 'ade'].")

    field, operator, raw = match.groups()
    wanted = _literal(raw)

    def test(item: Any) -> bool:
        value: Any = item

        for part in field.split("."):
            value = value.get(part, _MISSING) if isinstance(value, dict) else _MISSING

        if value is _MISSING:
            return False

        return _compare(value, operator, wanted)

    return test


def _literal(raw: str) -> Any:
    raw = raw.strip()

    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in "'\"":
        return raw[1:-1]

    try:
        return json.loads(raw)
    except ValueError:
        return raw


def _compare(value: Any, operator: str, wanted: Any) -> bool:
    if operator == "contains":
        return str(wanted).lower() in (str(value).lower() if not isinstance(value, list) else [str(v).lower() for v in value])

    left, right = _number(value), _number(wanted)

    if left is not None and right is not None:
        value, wanted = left, right
    elif operator in ("==", "!="):
        value, wanted = str(value).strip().lower(), str(wanted).strip().lower()
    else:
        return False

    outcome: bool = {
        "==": value == wanted,
        "!=": value != wanted,
        ">": value > wanted,
        ">=": value >= wanted,
        "<": value < wanted,
        "<=": value <= wanted,
    }[operator]

    return outcome


def _shown(value: Any) -> str:
    text = json.dumps(value, ensure_ascii=False, indent=1, default=str)

    return text if len(text) <= _MAX_CHARS else text[:_MAX_CHARS] + f"\n[{len(text) - _MAX_CHARS} more characters: narrow the query]"


def _make_json_query(*, folder: str | os.PathLike[str] = ".", name: str = "json_query") -> FunctionTool[..., Any]:
    place = _Folder(folder)

    def json_query(path: str, query: str = "") -> str:
        """Answer a question about a JSON file with a path expression, without reading the whole file.

        Args:
            path: The JSON file, relative to the folder.
            query: e.g. "orders[*].id", "orders[?status == 'paid'].total", "customer.address.city". Empty: the top-level fields.
        """
        target = place.path(path)

        try:
            data = json.loads(_text(target, place.show(target)))
        except ValueError as exc:
            raise QueryError(f"{place.show(target)} is not valid JSON ({exc}).") from exc

        if not query.strip():
            if isinstance(data, dict):
                return _shown({"fields": {key: type(value).__name__ for key, value in data.items()}})

            return _shown({"type": type(data).__name__, "length": len(data) if isinstance(data, list) else None, "first": data[0] if isinstance(data, list) and data else None})

        result = query_json(data, query)

        return _shown({"count": len(result), "values": result} if isinstance(result, list) else result)

    return tool(json_query, name=name, timeout=30.0, max_result_chars=_MAX_CHARS + 200, tags=("toolkit", "data"))


json_query = ConfigurableTool(_make_json_query, section="json_query")
"""Query a JSON file with a path expression. Configure the folder: ``json_query(folder="./data")``."""


# ============================================================================
# CSV
# ============================================================================

_WHERE = re.compile(r"^\s*(.+?)\s*(==|!=|>=|<=|=|>|<|contains)\s*(.*?)\s*$")
_AGGREGATES = ("count", "sum", "avg", "min", "max")


def _number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None

    if isinstance(value, (int, float)):
        return float(value)

    text = re.sub(r"[\s,₦$€£%]|NGN|KES|GHS|ZAR|USD", "", str(value))

    try:
        return float(text) if text else None
    except ValueError:
        return None


def _make_csv_query(*, folder: str | os.PathLike[str] = ".", name: str = "csv_query", max_rows: int = 200) -> FunctionTool[..., Any]:
    place = _Folder(folder)

    def csv_query(
        path: str,
        columns: list[str] | None = None,
        where: list[str] | None = None,
        group_by: str | None = None,
        aggregate: list[str] | None = None,
        order_by: str | None = None,
        limit: int = 50,
    ) -> str:
        """Filter, group and add up the rows of a CSV file. Call it with only the path first to see the columns.

        Args:
            path: The CSV file, relative to the folder.
            columns: Columns to return (default: all).
            where: Conditions that must all hold, e.g. ["city = Lagos", "amount > 1000", "item contains rice"].
            group_by: A column to group rows by.
            aggregate: With group_by (or alone, for the whole file): "count", "sum:amount", "avg:amount", "min:amount", "max:amount".
            order_by: A column to sort by; start with "-" for largest first, e.g. "-sum_amount".
            limit: Most rows to return.
        """
        target = place.path(path)
        text = _text(target, place.show(target))

        try:
            dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
        except csv.Error:
            dialect = csv.excel

        rows = list(csv.DictReader(io.StringIO(text), dialect=dialect))
        header = list(rows[0]) if rows else next(csv.reader(io.StringIO(text), dialect=dialect), [])
        lookup = {column.strip().lower(): column for column in header if column}

        def column(name: str) -> str:
            found = lookup.get(name.strip().lower())

            if found is None:
                raise QueryError(f"No column {name!r}. Columns: {', '.join(header)}")

            return found

        if not any((columns, where, group_by, aggregate, order_by)):
            return _shown({"rows": len(rows), "columns": header, "first_rows": rows[:3]})

        for condition in where or ():
            match = _WHERE.match(condition)

            if match is None:
                raise QueryError(f"Cannot read the condition {condition!r}. Use 'column = value', 'column > 10' or 'column contains text'.")

            name, operator, raw = match.groups()
            key, wanted, op = column(name), _literal(raw), "==" if operator == "=" else operator
            rows = [row for row in rows if _compare(row.get(key, ""), op, wanted)]

        result: list[dict[str, Any]]

        if group_by or aggregate:
            result = _grouped(rows, column(group_by) if group_by else None, aggregate or ["count"], column)
        else:
            chosen = [column(c) for c in columns] if columns else header
            result = [{c: row.get(c) for c in chosen} for row in rows]

        if order_by:
            descending = order_by.startswith("-")
            key_name = order_by.lstrip("-+").strip()
            present = next((k for k in (result[0] if result else {}) if k.lower() == key_name.lower()), None)

            if result and present is None:
                raise QueryError(f"Cannot sort by {key_name!r}. Choose one of: {', '.join(result[0])}")

            if present is not None:
                numeric = [row for row in result if _number(row[present]) is not None]
                other = [row for row in result if _number(row[present]) is None]
                numeric.sort(key=lambda row: _number(row[present]) or 0.0, reverse=descending)
                other.sort(key=lambda row: str(row[present]), reverse=descending)
                result = numeric + other  # rows with no number come last either way

        shown = result[: max(1, min(limit, max_rows))]

        return _shown({"matching_rows": len(rows), "returned": len(shown), "rows": shown})

    return tool(csv_query, name=name, timeout=60.0, max_result_chars=_MAX_CHARS + 200, tags=("toolkit", "data"))


def _grouped(rows: list[dict[str, Any]], key: str | None, aggregates: Iterable[str], column: Callable[[str], str]) -> list[dict[str, Any]]:
    plan: list[tuple[str, str | None, str]] = []

    for item in aggregates:
        function, _, name = item.partition(":")
        function = function.strip().lower()

        if function not in _AGGREGATES:
            raise QueryError(f"Unknown aggregate {item!r}. Use count, sum:column, avg:column, min:column or max:column.")

        if function != "count" and not name:
            raise QueryError(f"{function} needs a column, like '{function}:amount'.")

        source = column(name) if name else None
        plan.append((function, source, f"{function}_{name.strip().lower()}" if name else "count"))

    groups: dict[str, list[dict[str, Any]]] = {}

    for row in rows:
        groups.setdefault(str(row.get(key, "")).strip() if key else "all", []).append(row)

    out = []

    for value, members in groups.items():
        line: dict[str, Any] = {key: value} if key else {}

        for function, source, label in plan:
            numbers = [n for n in (_number(m.get(source, "")) for m in members) if n is not None] if source else []

            if function == "count":
                line[label] = len(members) if source is None else len(numbers)
            elif not numbers:
                line[label] = None
            else:
                total = {"sum": sum(numbers), "avg": sum(numbers) / len(numbers), "min": min(numbers), "max": max(numbers)}[function]
                line[label] = round(total, 4) if total != int(total) else int(total)

        out.append(line)

    return out


csv_query = ConfigurableTool(_make_csv_query, section="csv_query")
"""Filter, group and add up a CSV file's rows. Configure the folder: ``csv_query(folder="./data")``."""
