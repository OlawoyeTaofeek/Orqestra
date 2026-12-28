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
    """One model with its own name and settings, for ``LLM(models=[...])``.

    A plain ``"provider:model"`` string is enough for most code. Use ``Model`` when a model needs something of
    its own: an ``id`` to pick it by, a temperature, a key from somewhere other than the environment, a server
    address, or a price Orqestra does not know. ``Model`` is the same thing as an item of ``llm.models`` in
    ``llm.yml``, so code and the settings file describe a model the same way.

    Anything left out comes from the ``llm`` section's shared defaults, then from the provider's own settings.

    Args:
        model: ``"provider:model"``, such as ``"openai:gpt-4o-mini"`` or ``"ollama:llama3.2"``.
        id: The name to pick this model by (``chat(..., model="fast")``, ``Routing(prefer=[...])``). Defaults
            to the model name made safe: ``"deepseek:deepseek-chat"`` becomes ``"deepseek-chat"``. Letters,
            digits, ``_``, ``-`` and ``.``.
        type: The provider type, for a provider name of your own (``"openai_compat"`` for any
            OpenAI-compatible server).
        base_url: The server's address, for your own server or a proxy.
        api_key: The key, when it does not come from the provider's environment variable. Stored masked: it
            never appears in ``repr``, logs or traces.
        organization: The organisation or project, for providers that have one (OpenAI).
        api_version: The API version, for providers that need one (Azure OpenAI).
        region: The region, for providers that serve several.
        headers: Extra HTTP headers sent with every request.
        options: Extra fields sent in every request body, as they are.
        temperature: The default temperature, from 0 to 2.
        top_p: The default nucleus-sampling value, above 0 and at most 1.
        max_tokens: The default most output tokens.
        timeout: Seconds one request may take.
        reasoning: The default reasoning effort, for models that reason (``"low"``, ``"medium"``, ``"high"``).
        provider_options: Options for one provider only, by provider name.
        input_cost_per_mtok: Your price for input, in dollars per million tokens. It takes priority over
            every price list. Use ``0`` for a free local model, so cost limits work with it.
        output_cost_per_mtok: Your price for output, in dollars per million tokens.
        capabilities: What the model can do, for a model Orqestra does not know (your own deployment), so
            requests it cannot handle are still refused before they are sent.
        enabled: ``False`` keeps the model in the list without using it.

    Raises:
        ValueError: The model reference or the id is not valid, or a value is out of range.

    Example:
        ```python
        import orqestra as oq

        llm = oq.LLM(models=[
            oq.Model("openai:gpt-4o-mini", id="fast", temperature=0.2),
            oq.Model("ollama:llama3.2", id="local", input_cost_per_mtok=0, output_cost_per_mtok=0),
        ])

        llm.chat("Hello", model="local")   # pick one by its id
        ```

        A server of your own that speaks the OpenAI API (vLLM, LM Studio, llama.cpp):

        ```python
        local = oq.Model(
            "lab:qwen3-8b",
            type="openai_compat",
            base_url="http://localhost:8000/v1",
            api_key="none",   # a server without keys still needs a value
        )
        ```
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
