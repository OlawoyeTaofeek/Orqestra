"""Core data model architecture for the Orqestra SDK.

This module defines the foundational Pydantic model used throughout Orqestra.

Design goals:
    - Immutable model instances.
    - Strict and predictable validation.
    - Explicit schema definitions.
    - Safe serialization for API/configuration boundaries.
    - Consistent behavior across configuration, runtime, and telemetry models.
    - Readable reprs: a model holding a 2 MB image, a 100k-character tool
      output or a 1,536-float embedding must never flood a log or a notebook.
    - One error type per domain: a model can opt in to raising an Orqestra
      error (for example ``InvalidMessageError``) instead of pydantic's
      ``ValidationError``, so ``except OrqestraError`` really catches everything.

The base model is intentionally small. Domain-specific models should extend
this class rather than duplicating configuration or serialization behavior.

Two bases are provided:

    ``OrqestraModel``
        Strict. Immutable, rejects unknown fields. Use for everything Orqestra
        itself defines: config, messages, requests, responses, telemetry.

    ``OrqestraWireModel``
        Lenient. Same immutability, but *ignores* unknown fields. Use only for
        models that parse a third-party payload (a provider's raw response or
        stream event), because providers add fields without warning and an SDK
        must not crash when they do.

This module imports only pydantic, so it sits at the very bottom of the
dependency order (``core.models`` <- everything else).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal, Self

from pydantic import BaseModel, ConfigDict, ValidationError

__all__ = ["OrqestraModel", "OrqestraWireModel", "format_validation_error"]


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def format_validation_error(exc: ValidationError) -> str:
    """Condense a pydantic ``ValidationError`` into one readable line.

    ``"content.0.text: Input should be a valid string; role: Invalid role..."``
    """
    parts: list[str] = []

    for error in exc.errors():
        where = ".".join(str(item) for item in error["loc"])
        message = error["msg"]

        if message.startswith("Value error, "):
            message = message[len("Value error, "):]

        parts.append(f"{where}: {message}" if where else message)

    return "; ".join(parts) or str(exc)


class _Raw:
    """Shows as exactly its text in a repr (no quotes added)."""

    __slots__ = ("text",)

    def __init__(self, text: str) -> None:
        self.text = text

    def __repr__(self) -> str:
        return self.text


_REPR_STR_LIMIT = 200
_REPR_SEQ_LIMIT = 10
_REPR_MAX_DEPTH = 4


def _clip(value: Any, depth: int = 0) -> Any:
    """Return a display-only, size-bounded stand-in for ``value``.

    Used by ``__repr__`` only. It never touches stored data, equality or
    serialization.
    """
    if isinstance(value, str):
        if len(value) <= _REPR_STR_LIMIT:
            return value
        return _Raw(f"{value[:_REPR_STR_LIMIT]!r}...[+{len(value) - _REPR_STR_LIMIT} chars]")

    if depth >= _REPR_MAX_DEPTH:
        return value

    if type(value) in (list, tuple):
        shown: list[Any] = [_clip(item, depth + 1) for item in value[:_REPR_SEQ_LIMIT]]

        if len(value) > _REPR_SEQ_LIMIT:
            shown.append(_Raw(f"...[+{len(value) - _REPR_SEQ_LIMIT} items]"))

        return shown if type(value) is list else tuple(shown)

    if type(value) is dict:
        items = list(value.items())
        clipped: dict[Any, Any] = {key: _clip(item, depth + 1) for key, item in items[:_REPR_SEQ_LIMIT]}

        if len(items) > _REPR_SEQ_LIMIT:
            clipped[_Raw("...")] = _Raw(f"[+{len(items) - _REPR_SEQ_LIMIT} more]")

        return clipped

    return value


# ----------------------------------------------------------------------
# Base model
# ----------------------------------------------------------------------


class OrqestraModel(BaseModel):
    """Base model for all Orqestra SDK data structures.

    Orqestra models are immutable by default and reject unknown fields.
    This provides predictable behavior for configuration, provider
    definitions, requests, responses, and telemetry objects.

    Example:
        >>> class ModelConfig(OrqestraModel):
        ...     provider: str
        ...     model: str
        ...     temperature: float = 0.7
        ...
        >>> config = ModelConfig(
        ...     provider="openai",
        ...     model="gpt-5",
        ... )
        >>> config.provider
        'openai'
        >>> config.evolve(temperature=0.2).temperature
        0.2

    Notes:
        **Updates are validated.** Use ``evolve(**changes)`` to get a modified
        copy. ``model_copy(update={...})`` is overridden to do the same, because
        pydantic's own version skips every validator and can silently produce an
        invalid model. Both normalise and re-check the result.

        **Frozen is shallow.** ``frozen=True`` blocks ``model.field = x``, but a
        ``list`` or ``dict`` held in a field can still be mutated in place.
        Annotate sequence fields as ``tuple[...]`` (pydantic accepts a list on
        input and stores a tuple) to make them genuinely immutable, and treat
        free-form ``dict`` payloads as read-only.

        **Error type.** By default a failed validation raises pydantic's
        ``ValidationError`` (a ``ValueError``). A subclass can set
        ``validation_error_class`` to an Orqestra error and every construction
        path (``Model(...)``, ``from_dict``, ``from_json``, ``evolve``,
        ``model_copy``) will raise that instead, with a one-line message.

        **Repr.** Long strings, long sequences and large dicts are clipped in
        ``repr`` and ``str``; stored values are never changed. Hide a field from
        the repr entirely with ``Field(repr=False)``.

        Use ``to_dict()`` or ``to_json()`` when serializing the model, and
        ``from_dict()`` or ``from_json()`` to load one.
    """

    model_config = ConfigDict(
        # Models represent validated state and should not be mutated
        # after construction.
        frozen=True,
        # Unknown fields usually indicate configuration mistakes or typos.
        extra="forbid",
        # Allows fields to be populated using either their Python field name
        # or their configured serialization/validation alias.
        populate_by_name=True,
        # Validate defaults too, so a default_factory result is normalised
        # exactly like caller-supplied input.
        validate_default=True,
        # Protect only Pydantic's own ``model_validate*`` / ``model_dump*``
        # methods. The old ``"model_"`` prefix also warned on ordinary LLM
        # field names such as ``model_name`` or ``model_id``.
        protected_namespaces=("model_validate", "model_dump"),
    )

    #: Opt-in. Set on a subclass to an Orqestra error class (it must accept a
    #: single message argument) to have validation failures raised as that
    #: class instead of pydantic's ``ValidationError``. ``None`` keeps pydantic's.
    validation_error_class: ClassVar[type[Exception] | None] = None

    if not TYPE_CHECKING:  # keep IDE autocomplete for fields; wrap errors at runtime only

        def __init__(self, /, **data: Any) -> None:
            try:
                super().__init__(**data)
            except ValidationError as exc:
                converted = type(self)._convert_validation_error(exc)

                if converted is exc:
                    raise

                raise converted from exc

    @classmethod
    def _convert_validation_error(cls, exc: ValidationError) -> Exception:
        """Return ``exc`` unchanged, or the opted-in Orqestra error."""
        target = cls.validation_error_class

        if target is None:
            return exc

        return target(format_validation_error(exc))

    # ------------------------------------------------------------------
    # Serialization
    # ------------------------------------------------------------------

    def to_dict(
        self,
        *,
        mode: Literal["python", "json"] = "python",
        by_alias: bool = False,
        exclude_none: bool = False,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
    ) -> dict[str, Any]:
        """Return the model as a Python dictionary.

        Args:
            mode:
                ``"python"`` keeps rich Python values (enums, datetimes,
                ``SecretStr``). ``"json"`` returns only JSON-safe values,
                with secrets masked.

            by_alias:
                Use field aliases as keys.

            exclude_none:
                Exclude fields whose value is ``None``.

            exclude_unset:
                Exclude fields that were not explicitly provided when the
                model was created.

            exclude_defaults:
                Exclude fields whose value is equal to their default.

        Returns:
            A dictionary containing the serialized model data.

        Example:
            >>> config.to_dict(exclude_none=True)
        """
        return self.model_dump(
            mode=mode,
            by_alias=by_alias,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
            exclude_defaults=exclude_defaults,
        )

    def to_json(
        self,
        *,
        indent: int | None = None,
        by_alias: bool = False,
        exclude_none: bool = False,
        exclude_unset: bool = False,
        exclude_defaults: bool = False,
    ) -> str:
        """Return the model as a JSON string.

        Args:
            indent:
                Pretty-print with this many spaces. ``None`` is compact.

            by_alias:
                Use field aliases as keys.

            exclude_none:
                Exclude fields whose value is ``None``.

            exclude_unset:
                Exclude fields that were not explicitly provided.

            exclude_defaults:
                Exclude fields whose value is equal to their default.

        Returns:
            A JSON-formatted string containing the serialized model.
        """
        return self.model_dump_json(
            indent=indent,
            by_alias=by_alias,
            exclude_none=exclude_none,
            exclude_unset=exclude_unset,
            exclude_defaults=exclude_defaults,
        )

    @classmethod
    def from_dict(cls, data: Any) -> Self:
        """Build and validate a model from a mapping (the inverse of ``to_dict``)."""
        try:
            return cls.model_validate(data)
        except ValidationError as exc:
            converted = cls._convert_validation_error(exc)

            if converted is exc:
                raise

            raise converted from exc

    @classmethod
    def from_json(cls, data: str | bytes | bytearray) -> Self:
        """Build and validate a model from JSON (the inverse of ``to_json``)."""
        try:
            return cls.model_validate_json(data)
        except ValidationError as exc:
            converted = cls._convert_validation_error(exc)

            if converted is exc:
                raise

            raise converted from exc

    # ------------------------------------------------------------------
    # Immutable updates
    # ------------------------------------------------------------------

    def evolve(self, **changes: Any) -> Self:
        """Return a validated copy with ``changes`` applied.

        Orqestra models are frozen, so "changing" one means building a new
        one. Unlike pydantic's ``model_copy(update=...)``, which skips
        validation and normalization, ``evolve`` runs every validator, so the
        result is guaranteed to be as valid as a freshly constructed model.

        Args:
            **changes:
                Field names and their new values.

        Raises:
            TypeError:
                A name in ``changes`` is not a field of this model (catches
                typos, even on models that ignore unknown input).
            pydantic.ValidationError:
                The resulting values are invalid (or the model's
                ``validation_error_class``, if it sets one).

        Example:
            >>> config.evolve(temperature=0.2)
        """
        fields = type(self).model_fields
        unknown = sorted(changes.keys() - fields.keys())

        if unknown:
            raise TypeError(
                f"{type(self).__name__}.evolve() got unknown field(s): "
                f"{', '.join(unknown)}."
            )

        data = {name: getattr(self, name) for name in fields}
        data.update(changes)

        return type(self).from_dict(data)

    def model_copy(
        self,
        *,
        update: Mapping[str, Any] | None = None,
        deep: bool = False,
    ) -> Self:
        """Copy the model. Unlike pydantic's, ``update`` is validated.

        Pydantic's ``model_copy(update=...)`` writes the values in without
        running any validator, so ``msg.model_copy(update={"content": ...})``
        could leave un-normalised data behind. Here ``update`` goes through
        ``evolve``. With no ``update`` this is pydantic's plain copy.
        """
        copied = super().model_copy(deep=deep)

        if not update:
            return copied

        return copied.evolve(**update)

    # ------------------------------------------------------------------
    # Display
    # ------------------------------------------------------------------

    def __repr_args__(self) -> Any:
        for name, value in super().__repr_args__():
            yield name, _clip(value)


class OrqestraWireModel(OrqestraModel):
    """Base for models that parse third-party (provider) payloads.

    Identical to ``OrqestraModel`` except that unknown fields are ignored
    instead of rejected. Provider APIs add response and stream-event fields
    over time; parsing them with a strict model would break the SDK the day
    a provider ships a new field.

    Use this only at the provider boundary, to read what a provider sent.
    Orqestra's own neutral models (messages, requests, responses) should stay
    on ``OrqestraModel``.
    """

    model_config = ConfigDict(extra="ignore")