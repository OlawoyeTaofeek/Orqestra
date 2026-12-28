"""Metadata filters: one way to write them, run the same way by every vector store.

    from orqestra.knowledge import F

    F("lang") == "yo"
    (F("year") >= 2020) & F("kind").is_in(["policy", "faq"])
    ~(F("draft") == True) | (F("owner") == "ops")

The same filters as a dictionary (the shape Chroma and MongoDB use), handy in settings files::

    {"lang": "yo", "year": {"$gte": 2020}, "$or": [{"kind": "policy"}, {"kind": "faq"}]}

Rules every store follows (the conformance kit checks them):

* Values are ``str``, ``int``, ``float`` or ``bool``. ``True`` is not ``1``: a boolean only equals a boolean.
* ``>``, ``>=``, ``<``, ``<=`` compare numbers only (``int`` and ``float`` compare with each other).
* A record without the field matches ``!=`` and ``not_in`` (it is not equal to the value), and nothing else.
* ``~`` (not) is exact negation: ``~(F("a") == 1)`` matches everything ``F("a") == 1`` does not.

A store that cannot run part of a filter refuses it with ``UnsupportedFilterError`` before any call; it never drops
the part and returns more than you asked for.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias

from orqestra.core.errors import UnsupportedFilterError

__all__ = [
    "And",
    "Compare",
    "F",
    "Filter",
    "FilterLike",
    "Not",
    "Or",
    "Scalar",
    "all_of",
    "matches",
    "operators_in",
    "to_filter",
]

Scalar: TypeAlias = str | int | float | bool
Operator = Literal["eq", "ne", "gt", "gte", "lt", "lte", "in", "nin"]

RANGE_OPERATORS = frozenset({"gt", "gte", "lt", "lte"})
ALL_OPERATORS: frozenset[str] = frozenset({"eq", "ne", "gt", "gte", "lt", "lte", "in", "nin", "and", "or", "not"})
_DICT_OPERATORS: dict[str, Operator] = {
    "$eq": "eq", "$ne": "ne", "$gt": "gt", "$gte": "gte", "$lt": "lt", "$lte": "lte", "$in": "in", "$nin": "nin",
}


class _Combinable:
    """``&``, ``|`` and ``~`` for every filter node."""

    __slots__ = ()

    def __and__(self, other: Filter) -> And:
        return And((*_parts(self, And), *_parts(other, And)))

    def __or__(self, other: Filter) -> Or:
        return Or((*_parts(self, Or), *_parts(other, Or)))

    def __invert__(self) -> Not:
        return Not(self)  # type: ignore[arg-type]


def _parts(node: object, kind: type) -> tuple[Filter, ...]:
    """Flatten ``(a & b) & c`` into one ``And`` of three."""
    return node.items if isinstance(node, kind) else (node,)  # type: ignore[attr-defined, return-value]


@dataclass(frozen=True, slots=True)
class Compare(_Combinable):
    """One condition on one field: ``field <op> value``.

    Usually written with ``F``, as in ``F("year") >= 2020``.

    Attributes:
        field: The metadata key.
        op: ``"eq"``, ``"ne"``, ``"gt"``, ``"gte"``, ``"lt"``, ``"lte"``, ``"in"`` or ``"nin"``.
        value: The value compared with; a tuple for ``in`` and ``nin``.

    Raises:
        UnsupportedFilterError: The field is empty, the value has an unsupported type, or a range operator was
            given something that is not a number.
    """

    field: str
    op: Operator
    value: Scalar | tuple[Scalar, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.field, str) or not self.field:
            raise UnsupportedFilterError("A filter field must be a non-empty string.")

        if self.op in ("in", "nin"):
            if not isinstance(self.value, tuple) or not self.value:
                raise UnsupportedFilterError(f"'{self.op}' on '{self.field}' needs a non-empty list of values.")

            for item in self.value:
                _check_scalar(self.field, item)
        elif self.op in RANGE_OPERATORS:
            if isinstance(self.value, bool) or not isinstance(self.value, int | float):
                raise UnsupportedFilterError(f"'{self.op}' on '{self.field}' compares numbers only; got {self.value!r}.")
        else:
            _check_scalar(self.field, self.value)


@dataclass(frozen=True, slots=True)
class And(_Combinable):
    """A filter that matches when every one of its conditions matches. Written ``a & b``.

    Attributes:
        items: The conditions, at least one.
    """

    items: tuple[Filter, ...]

    def __post_init__(self) -> None:
        if not self.items:
            raise UnsupportedFilterError("An 'and' filter needs at least one condition.")


@dataclass(frozen=True, slots=True)
class Or(_Combinable):
    """A filter that matches when at least one of its conditions matches. Written ``a | b``.

    Attributes:
        items: The conditions, at least one.
    """

    items: tuple[Filter, ...]

    def __post_init__(self) -> None:
        if not self.items:
            raise UnsupportedFilterError("An 'or' filter needs at least one condition.")


@dataclass(frozen=True, slots=True)
class Not(_Combinable):
    """A filter that matches exactly when its condition does not. Written ``~a``.

    Attributes:
        item: The condition negated.
    """

    item: Filter


Filter: TypeAlias = Compare | And | Or | Not
FilterLike: TypeAlias = Filter | Mapping[str, Any]


class F:
    """A metadata field, used to write filters with Python's own operators.

    Comparisons (``==``, ``!=``, ``>``, ``>=``, ``<``, ``<=``) and ``is_in`` / ``not_in`` give conditions, which
    combine with ``&``, ``|`` and ``~``. Put each comparison in brackets when combining, because ``&`` binds more
    tightly than ``==`` in Python.

    Args:
        name: The metadata key.

    Example:
        ```python
        from orqestra.knowledge import F

        recent = (F("year") >= 2020) & F("kind").is_in(["policy", "faq"])
        kb.search("returns", filter=recent)
        ```
    """

    __slots__ = ("name",)

    def __init__(self, name: str) -> None:
        """Refer to the metadata field ``name``."""
        self.name = name

    def __eq__(self, value: Scalar) -> Compare:  # type: ignore[override]
        return Compare(self.name, "eq", value)

    def __ne__(self, value: Scalar) -> Compare:  # type: ignore[override]
        return Compare(self.name, "ne", value)

    def __gt__(self, value: float) -> Compare:
        return Compare(self.name, "gt", value)

    def __ge__(self, value: float) -> Compare:
        return Compare(self.name, "gte", value)

    def __lt__(self, value: float) -> Compare:
        return Compare(self.name, "lt", value)

    def __le__(self, value: float) -> Compare:
        return Compare(self.name, "lte", value)

    def is_in(self, values: Iterable[Scalar]) -> Compare:
        """Match when the field equals any of ``values``.

        Args:
            values: The accepted values; at least one.

        Returns:
            A condition.
        """
        return Compare(self.name, "in", tuple(values))

    def not_in(self, values: Iterable[Scalar]) -> Compare:
        """Match when the field equals none of ``values``, or is missing.

        Args:
            values: The excluded values; at least one.

        Returns:
            A condition.
        """
        return Compare(self.name, "nin", tuple(values))

    __hash__ = None  # type: ignore[assignment]

    def __repr__(self) -> str:
        return f"F({self.name!r})"


def _check_scalar(field: str, value: object) -> None:
    if not isinstance(value, str | int | float | bool):
        raise UnsupportedFilterError(f"Filter values must be str, int, float or bool; '{field}' got {type(value).__name__}.")


# ------------------------------------------------------------------ parsing
def to_filter(value: FilterLike | None) -> Filter | None:
    """Turn a filter or a dictionary into a ``Filter``.

    The dictionary form is the one Chroma and MongoDB use, handy in settings files.

    Args:
        value: A ``Filter``, a dictionary, or None.

    Returns:
        A ``Filter``, or None for None and ``{}``.

    Raises:
        UnsupportedFilterError: The dictionary has an unknown operator or a malformed condition.

    Example:
        ```python
        from orqestra.knowledge.filters import to_filter

        node = to_filter({"lang": "yo", "year": {"$gte": 2020}})
        ```
    """
    if value is None:
        return None

    if isinstance(value, Compare | And | Or | Not):
        return value

    if not isinstance(value, Mapping):
        raise UnsupportedFilterError(f"A filter is built with F(...) or written as a dict, not {type(value).__name__}.")

    parts = [_parse_entry(key, item) for key, item in value.items()]

    if not parts:
        return None

    return parts[0] if len(parts) == 1 else And(tuple(parts))


def _parse_entry(key: str, value: Any) -> Filter:
    if key in ("$and", "$or"):
        if not isinstance(value, Sequence) or isinstance(value, str) or not value:
            raise UnsupportedFilterError(f"'{key}' takes a non-empty list of filters.")

        items = tuple(f for f in (to_filter(v) for v in value) if f is not None)

        if not items:
            raise UnsupportedFilterError(f"'{key}' takes a non-empty list of filters.")

        return And(items) if key == "$and" else Or(items)

    if key == "$not":
        inner = to_filter(value)

        if inner is None:
            raise UnsupportedFilterError("'$not' takes a filter.")

        return Not(inner)

    if key.startswith("$"):
        raise UnsupportedFilterError(f"Unknown filter operator '{key}'. Use $and, $or, $not, or a field name.")

    if isinstance(value, Mapping):
        conditions: list[Filter] = []

        for op_key, operand in value.items():
            op = _DICT_OPERATORS.get(op_key)

            if op is None:
                raise UnsupportedFilterError(f"Unknown operator '{op_key}' on '{key}'. Use one of {', '.join(_DICT_OPERATORS)}.")

            if op in ("in", "nin"):
                if isinstance(operand, str) or not isinstance(operand, Sequence):
                    raise UnsupportedFilterError(f"'{op_key}' on '{key}' takes a list.")

                conditions.append(Compare(key, op, tuple(operand)))
            else:
                conditions.append(Compare(key, op, operand))

        if not conditions:
            raise UnsupportedFilterError(f"'{key}' has an empty condition.")

        return conditions[0] if len(conditions) == 1 else And(tuple(conditions))

    return Compare(key, "eq", value)


def all_of(*filters: FilterLike | None) -> Filter | None:
    """Join filters with "and", skipping the empty ones.

    Args:
        *filters: Filters, dictionaries or None.

    Returns:
        One ``Filter``, or None when all were empty.
    """
    parts = [f for f in (to_filter(item) for item in filters) if f is not None]

    if not parts:
        return None

    return parts[0] if len(parts) == 1 else And(tuple(p for part in parts for p in _parts(part, And)))


def operators_in(node: Filter) -> set[str]:
    """Every operator a filter uses, so a store can check it is able to run it.

    Args:
        node: The filter.

    Returns:
        A set such as ``{"eq", "and", "not"}``.
    """
    if isinstance(node, Compare):
        return {node.op}

    if isinstance(node, Not):
        return {"not"} | operators_in(node.item)

    return {"and" if isinstance(node, And) else "or"}.union(*(operators_in(item) for item in node.items))


# ------------------------------------------------------------------ evaluation
_MISSING = object()


def _same_type_equal(left: object, right: object) -> bool:
    if isinstance(left, bool) or isinstance(right, bool):
        return isinstance(left, bool) and isinstance(right, bool) and left == right

    if isinstance(left, int | float) and isinstance(right, int | float):
        return left == right

    return type(left) is type(right) and left == right


def _number(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float):
        return None

    return float(value)


def matches(node: Filter | None, metadata: Mapping[str, Any]) -> bool:
    """Whether a record passes a filter, by the rules in this module's documentation.

    Args:
        node: The filter, or None, which matches everything.
        metadata: The record's metadata.

    Returns:
        True when it passes.

    Example:
        ```python
        from orqestra.knowledge import F
        from orqestra.knowledge.filters import matches

        matches(F("year") >= 2020, {"year": 2024})     # True
        matches(F("draft") == True, {"draft": 1})      # False: 1 is not True
        ```
    """
    if node is None:
        return True

    if isinstance(node, And):
        return all(matches(item, metadata) for item in node.items)

    if isinstance(node, Or):
        return any(matches(item, metadata) for item in node.items)

    if isinstance(node, Not):
        return not matches(node.item, metadata)

    value = metadata.get(node.field, _MISSING)

    if node.op == "eq":
        return value is not _MISSING and _same_type_equal(value, node.value)

    if node.op == "ne":
        return value is _MISSING or not _same_type_equal(value, node.value)

    if node.op in ("in", "nin"):
        found = value is not _MISSING and any(_same_type_equal(value, item) for item in node.value)  # type: ignore[union-attr]

        return found if node.op == "in" else not found

    left, right = _number(value), _number(node.value)

    if left is None or right is None:
        return False

    return {"gt": left > right, "gte": left >= right, "lt": left < right, "lte": left <= right}[node.op]
