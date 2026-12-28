"""Prompt templates: messages with ``{placeholders}``, filled from a dict before the model is called.

    from orqestra.chains import template, placeholder

    prompt = template(
        system="Answer from the context only. Cite passages as [1], [2].",
        user="Context:\\n{context}\\n\\nQuestion: {question}",
    )
    prompt.variables                                  # ('context', 'question')
    prompt.format(context="...", question="...")      # [SystemMessage, HumanMessage]

Placeholders are ``{name}`` (a Python identifier). Write ``{{`` and ``}}`` for literal braces, as in ``str.format``.
Anything else in braces (``{0}``, ``{a.b}``, ``{x!r}``) is refused when the template is made: those would reach into
your objects, and a value that contains braces is inserted as it is, never read as a template, so text from a document
or a user cannot add placeholders of its own.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from orqestra.core.errors import TemplateError
from orqestra.core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, assistant, system, user

__all__ = ["Placeholder", "Template", "placeholder", "template"]

_TOKEN = re.compile(r"\{\{|\}\}|\{([^{}]*)\}|[{}]")
_ROLES = {"system": system, "user": user, "human": user, "assistant": assistant, "ai": assistant}


@dataclass(frozen=True)
class _Var:
    name: str


def _compile(text: str, where: str) -> tuple[str | _Var, ...]:
    parts: list[str | _Var] = []
    literal: list[str] = []
    position = 0

    for match in _TOKEN.finditer(text):
        literal.append(text[position : match.start()])
        token = match.group(0)
        position = match.end()

        if token in ("{{", "}}"):
            literal.append(token[0])
            continue

        name = match.group(1)

        if name is None or not name.strip().isidentifier():
            shown = token if len(token) < 40 else token[:37] + "..."
            raise TemplateError(
                f"The {where} has {shown!r}, which is not a placeholder. Placeholders are {{name}}; "
                "write {{ and }} for literal braces (for example in a JSON example)."
            )

        if literal:
            parts.append("".join(literal))
            literal = []
        parts.append(_Var(name.strip()))

    literal.append(text[position:])
    if "".join(literal):
        parts.append("".join(literal))

    return tuple(parts)


@dataclass(frozen=True)
class Placeholder:
    """A slot in a template for a list of messages, filled when the template is formatted.

    Use it for a conversation so far or for worked examples. Make one with ``placeholder(...)``.

    Attributes:
        name: The key the messages are passed under.
        optional: When True, the template may be formatted without it and the slot is left out.
    """

    name: str
    optional: bool = False


def placeholder(name: str, *, optional: bool = False) -> Placeholder:
    """Make a slot in a template for a list of messages, such as the conversation so far.

    Args:
        name: The key you will pass the messages under. It must be a Python identifier.
        optional: Allow the template to be formatted without it.

    Returns:
        A ``Placeholder`` to put in the ``messages`` of ``template(...)``.

    Raises:
        TemplateError: ``name`` is not a Python identifier.

    Example:
        ```python
        from orqestra.chains import placeholder, template

        chat = template(
            system="You are a helpful shop assistant.",
            messages=[placeholder("history", optional=True)],
            user="{question}",
        )
        chat.variables                      # ('question',)
        ```
    """
    if not name.isidentifier():
        raise TemplateError(f"A placeholder name must be a Python identifier, not {name!r}.")

    return Placeholder(name, optional=optional)


@dataclass(frozen=True)
class _Part:
    role: str
    parts: tuple[str | _Var, ...]


@dataclass(frozen=True)
class Template:
    """A reusable list of messages with ``{placeholders}``. Make one with ``template(...)``.

    Use it on its own (``prompt.format(question=...)``) or as the first step of a chain
    (``prompt >> llm >> parse()``), where the chain's input is a dict of values. When the template needs
    exactly one value, you may pass that value on its own.

    A template is immutable: ``partial`` and ``named`` return copies.

    Attributes:
        items: The message parts and placeholder slots, in order.
        name: Shown in errors and trace events.
        fixed: Values already set with ``partial``.

    Example:
        ```python
        from orqestra.chains import template

        prompt = template(system="Reply in {language}.", user="{question}")
        prompt.variables                    # ('language', 'question')
        yoruba = prompt.partial(language="Yoruba")
        yoruba.format(question="Hello")     # [SystemMessage, HumanMessage]
        ```
    """

    items: tuple[_Part | Placeholder, ...]
    name: str = "template"
    fixed: Mapping[str, Any] = field(default_factory=dict)

    @property
    def variables(self) -> tuple[str, ...]:
        """The names of the values the template still needs, in order of first use.

        Values fixed by ``partial`` and optional placeholder slots are not listed.
        """
        seen: dict[str, None] = {}

        for item in self.items:
            if isinstance(item, Placeholder):
                names = [] if item.optional else [item.name]
            else:
                names = [p.name for p in item.parts if isinstance(p, _Var)]
            seen.update((n, None) for n in names if n not in self.fixed)

        return tuple(seen)

    def partial(self, **values: Any) -> Template:
        """Fix some values now and leave the rest for later.

        Args:
            **values: The values to fix.

        Returns:
            A new ``Template``. This one is not changed.

        Example:
            ```python
            support = prompt.partial(language="Hausa")
            ```
        """
        return Template(self.items, self.name, {**self.fixed, **values})

    def named(self, name: str) -> Template:
        """Return a copy of the template with a name, used in errors and trace events.

        Args:
            name: The new name.

        Returns:
            A new ``Template``.
        """
        return Template(self.items, name, self.fixed)

    def _values(self, values: Mapping[str, Any]) -> dict[str, Any]:
        merged = {**self.fixed, **values}
        optional = {i.name for i in self.items if isinstance(i, Placeholder) and i.optional}
        missing = tuple(n for n in self.variables if n not in merged and n not in optional)

        if missing:
            given = ", ".join(sorted(values)) or "nothing"
            raise TemplateError(
                f"Template {self.name!r} needs {', '.join(missing)}; it was given {given}.", missing=missing, template=self.name
            )

        return merged

    def format(self, values: Mapping[str, Any] | None = None, /, **more: Any) -> list[BaseMessage]:
        """Fill every placeholder and return the messages.

        Values are inserted with ``str()`` and are never read as templates, so braces in a document or in user
        input stay as ordinary text.

        Args:
            values: The values by name. A placeholder slot takes a message or a list of messages.
            **more: More values, as keyword arguments. These override ``values``.

        Returns:
            The filled messages, ready to send to a model.

        Raises:
            TemplateError: A value is missing, or a placeholder slot got something that is not a list of messages.
                This happens before any model call.

        Example:
            ```python
            from orqestra.chains import template

            messages = template("Translate to {language}: {text}").format(language="Igbo", text="Good morning")
            ```
        """
        merged = self._values({**(values or {}), **more})
        messages: list[BaseMessage] = []

        for item in self.items:
            if isinstance(item, Placeholder):
                messages.extend(self._slot(item, merged.get(item.name)))
                continue

            text = "".join(p if isinstance(p, str) else _text(merged[p.name]) for p in item.parts)
            messages.append(_ROLES[item.role](text))

        return messages

    def text(self, values: Mapping[str, Any] | None = None, /, **more: Any) -> str:
        """Fill the template and return it as one string, the messages' text joined by blank lines.

        Args:
            values: The values by name.
            **more: More values, as keyword arguments.

        Returns:
            The filled text, without role information.

        Raises:
            TemplateError: A value is missing.

        Example:
            ```python
            from orqestra.chains import template

            template("Hello {name}").text(name="Ada")     # 'Hello Ada'
            ```
        """
        return "\n\n".join(m.text for m in self.format(values, **more))

    def _slot(self, slot: Placeholder, value: Any) -> list[BaseMessage]:
        if value is None:
            return []

        if isinstance(value, BaseMessage):
            return [value]

        if isinstance(value, Sequence) and not isinstance(value, str) and all(isinstance(m, BaseMessage) for m in value):
            return list(value)

        raise TemplateError(
            f"Placeholder {slot.name!r} of template {self.name!r} takes a list of messages, not {type(value).__name__}.",
            template=self.name,
        )

    def __rshift__(self, other: Any) -> Any:
        from orqestra.chains.steps import step

        return step(self) >> other

    def __rrshift__(self, other: Any) -> Any:
        from orqestra.chains.steps import step

        return step(other) >> step(self)

    def __repr__(self) -> str:
        roles = ", ".join(i.role if isinstance(i, _Part) else f"<{i.name}>" for i in self.items)
        return f"Template({self.name!r}: {roles}; needs {', '.join(self.variables) or 'nothing'})"


def _text(value: Any) -> str:
    return value if isinstance(value, str) else str(value)


def template(
    text: str | None = None,
    /,
    *,
    system: str | None = None,
    user: str | None = None,
    messages: Iterable[tuple[str, str] | Placeholder | BaseMessage] = (),
    name: str = "template",
) -> Template:
    """Create a prompt template.

    The messages are built in this order: ``system``, then ``messages``, then the user message (``text`` or
    ``user``).

    Args:
        text: The user message, for a one-message template. Do not give both ``text`` and ``user``.
        system: A system message.
        user: A user message, placed last.
        messages: Further messages in order. Each is a ``(role, text)`` pair with role ``"system"``, ``"user"``
            (or ``"human"``) or ``"assistant"`` (or ``"ai"``), a ``placeholder(...)`` slot, or a ready message
            whose text is used as it is, not as a template.
        name: Shown in errors and trace events.

    Returns:
        A ``Template``.

    Raises:
        TemplateError: A brace that is not a placeholder (write ``{{`` and ``}}`` for literal braces), an unknown
            role, both ``text`` and ``user``, or no message at all.

    Example:
        ```python
        from orqestra.chains import template

        summary = template("Summarise:\\n{text}")

        grounded = template(
            system="Answer from the context only. Cite passages as [1], [2].",
            user="Context:\\n{context}\\n\\nQuestion: {question}",
        )
        grounded.variables                  # ('context', 'question')
        ```
    """
    if text is not None and user is not None:
        raise TemplateError("Give the user message once: as the first argument or as user=, not both.")

    items: list[_Part | Placeholder] = []

    if system is not None:
        items.append(_Part("system", _compile(system, "system message")))

    for entry in messages:
        if isinstance(entry, Placeholder):
            items.append(entry)
        elif isinstance(entry, BaseMessage):
            role = _role_of(entry)
            items.append(_Part(role, (entry.text,)))
        else:
            role, body = entry
            if role not in _ROLES:
                raise TemplateError(f"Unknown role {role!r}; use one of {', '.join(sorted(_ROLES))}.")
            items.append(_Part(role, _compile(body, f"{role} message")))

    last = text if text is not None else user
    if last is not None:
        items.append(_Part("user", _compile(last, "user message")))

    if not items:
        raise TemplateError("A template needs at least one message: template('...'), system=, user= or messages=.")

    return Template(tuple(items), name)


def _role_of(message: BaseMessage) -> str:
    if isinstance(message, SystemMessage):
        return "system"
    if isinstance(message, AIMessage):
        return "assistant"
    if isinstance(message, HumanMessage):
        return "user"

    raise TemplateError(f"A template can hold system, user and assistant messages, not {type(message).__name__}.")
