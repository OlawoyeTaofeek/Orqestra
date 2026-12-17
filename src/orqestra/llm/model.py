# src/orqestra/llm/model.py
"""``Model``: one model with its own options, for ``LLM(models=[...])``.

>>> LLM(models="openai:gpt-5")                                           # one model, as a string
>>> LLM(models=Model("openai:gpt-5", id="main", temperature=0.2))        # one, with options
>>> LLM(models=["openai:gpt-5", Model("deepseek:deepseek-chat", id="cheap", max_tokens=800)])

``Model`` *is* a ``ModelEntry`` (the item of ``llm.models`` in ``llm.yml``), so code and YAML describe a
model the same way. Only the spelling differs: ``Model("provider:name", ...)`` takes the reference first,
and ``id`` defaults to the model name made safe (``deepseek:deepseek-chat`` -> ``deepseek-chat``).
Two models with the same name from different providers get the provider added (``openai-gpt-4o``).
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import SecretStr

from orqestra.core.settings import ModelEntry, parse_model_ref
from orqestra.core.types import ModelCapabilities

__all__ = ["Model", "as_entries"]

_UNSAFE = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_id(text: str) -> str:
    cleaned = _UNSAFE.sub("-", text).strip("-._")

    return cleaned or "model"


class Model(ModelEntry):
    """One model: ``Model("openai:gpt-5", id="main", temperature=0.2, api_key="sk-...")``.

    Every ``ModelEntry`` field is accepted as a keyword. Anything left out falls back to the ``llm``
    section's shared defaults, then to the provider's own configuration.
    """

    def __init__(
        self,
        model: str,
        *,
        id: str | None = None,
        type: str | None = None,
        base_url: str | None = None,
        api_key: str | SecretStr | None = None,
        organization: str | None = None,
        api_version: str | None = None,
        region: str | None = None,
        headers: Mapping[str, str] | None = None,
        options: Mapping[str, Any] | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
        reasoning: str | None = None,
        provider_options: Mapping[str, Mapping[str, Any]] | None = None,
        input_cost_per_mtok: float | None = None,
        output_cost_per_mtok: float | None = None,
        capabilities: ModelCapabilities | None = None,
        enabled: bool = True,
    ) -> None:
        values: dict[str, Any] = {
            "type": type,
            "base_url": base_url,
            "api_key": api_key,
            "organization": organization,
            "api_version": api_version,
            "region": region,
            "headers": dict(headers) if headers else None,
            "options": dict(options) if options else None,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "timeout": timeout,
            "reasoning": reasoning,
            "provider_options": {k: dict(v) for k, v in provider_options.items()}
            if provider_options
            else None,
            "input_cost_per_mtok": input_cost_per_mtok,
            "output_cost_per_mtok": output_cost_per_mtok,
            "capabilities": capabilities,
        }
        chosen = id or _safe_id(parse_model_ref(model).model)
        super().__init__(
            model=model,
            id=chosen,
            enabled=enabled,
            **{k: v for k, v in values.items() if v is not None},
        )


def as_entries(
    models: str | ModelEntry | Iterable[str | ModelEntry],
) -> tuple[ModelEntry, ...]:
    """Turn what ``LLM(models=...)`` accepts into entries with unique ids.

    Accepts one ``"provider:model"`` string or ``Model``/``ModelEntry``, or a list mixing them. A string
    becomes ``Model(string)``; if its generated id is already taken, the provider is put in front
    (``openai-gpt-4o``). Two ``Model`` objects with the same id are an error: give each its own ``id``.

    Raises:
        ValueError: Nothing was given, or two ``Model`` objects share an id.
    """
    items: list[str | ModelEntry] = (
        [models] if isinstance(models, (str, ModelEntry)) else list(models)
    )

    if not items:
        raise ValueError("models must name at least one model.")

    taken = {item.id for item in items if isinstance(item, ModelEntry)}
    seen: set[str] = set()
    result: list[ModelEntry] = []

    for item in items:
        if isinstance(item, ModelEntry):
            entry = item
        else:
            ref = parse_model_ref(item)
            wanted = _safe_id(ref.model)
            chosen = (
                wanted
                if wanted not in taken and wanted not in seen
                else _safe_id(f"{ref.provider}-{ref.model}")
            )
            entry = Model(item, id=chosen)

        if entry.id in seen:
            raise ValueError(
                f"Two models share the id {entry.id!r}. Give each its own id: Model(..., id='...')."
            )

        seen.add(entry.id)
        result.append(entry)

    return tuple(result)
