"""Settings for the Orqestra SDK: typed configuration from YAML, environment and code.

One ``Settings`` object answers every "how should Orqestra behave" question: which
model by default, which providers and base URLs, how to retry, what to fall back
to, how much a run may spend, what telemetry to keep. It is built from layers, so
a laptop, a CI job and a production deployment can differ without code changes.

Precedence (lowest to highest)
------------------------------
1. Built-in defaults.
2. User file: ``~/.orqestra/config.yaml`` (or ``$ORQESTRA_HOME/config.yaml``).
3. Project files: in the nearest directory (walking up from the working directory) that has
   any of ``orqestra.yaml``, ``orqestra.yml``, ``.orqestra.yaml``, ``llm.yaml``, ``llm.yml``,
   all that exist are merged in that order. Or the single file named by ``$ORQESTRA_CONFIG``.
4. Environment: ``ORQESTRA_<SECTION>__<FIELD>``, for example
   ``ORQESTRA_LLM__DEFAULT=strong`` or ``ORQESTRA_BUDGET__MAX_COST_USD=2.5``.
5. Explicit overrides: ``load_settings(overrides={...})`` or ``oq.settings.configure(...)``.

Example (``llm.yml``, or an ``llm:`` section inside ``orqestra.yaml``)::

    llm:
      temperature: 0.2          # shared defaults for every model below
      max_tokens: 1000
      timeout: 30
      models:
        - id: cheap
          model: deepseek:deepseek-chat
          api_key: ${DEEPSEEK_API_KEY}
        - id: strong
          model: openai:gpt-4o
          api_key: ${OPENAI_API_KEY}
          temperature: 0.1      # per-model override
      routing:                  # choose the first model to try
        strategy: cost
        max_cost_per_request: 0.05
        prefer: [cheap]
      retry:                    # same model, transient failures
        max_attempts: 3
        retry_on: [rate_limit, timeout, server_error, connection_error]
      fallback:                 # next model after retries are used up
        order: cost
        max_models: 4
        cooldown: 60
      on_all_failed: raise

Other top-level sections: ``providers`` (connection defaults per provider),
``budget``, ``telemetry``, ``run_timeout``.

Secrets
-------
Config files are committed to git, so a **plaintext secret in a file is refused**
(``SecretInConfigError``, with the file and line). Write an environment reference
(``${OPENAI_API_KEY}``, ``${KEY:-default}``, ``${env:KEY}``) instead. Write them in block
style or in quotes: inside a flow mapping ``{...}`` a bare ``${VAR}`` is invalid YAML. References in
secret fields stay *unresolved* inside ``Settings`` and are looked up only when
used (``settings.api_key("openai")``), so a config naming five providers loads fine
when only one key is set. Secrets never appear in ``repr`` or ``to_dict(mode="json")``.

Errors
------
Bad YAML, unknown fields and wrong types raise ``ConfigFileError`` with the file
and line. A ``routing.prefer`` or ``fallback.order`` that names an unknown model id, or two models
with the same id, is reported the same way.

This module imports only other ``core`` modules, ``pydantic`` and ``yaml``.
"""

from __future__ import annotations

import contextvars
import os
import re
import threading
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import yaml
from pydantic import Field, SecretStr, ValidationError, field_validator, model_validator

from .context import Budget
from .errors import (
    AuthenticationError,
    CapabilityMismatchError,
    ConfigFileError,
    ConfigurationError,
    ContentPolicyViolationError,
    ContextWindowExceededError,
    EnvironmentVariableMissingError,
    InvalidModelReferenceError,
    InvalidResponseError,
    MissingCredentialsError,
    ModelLoadingError,
    ProviderConnectionError,
    ProviderServerError,
    ProviderTimeoutError,
    QuotaExceededError,
    RateLimitError,
    SecretInConfigError,
    StreamError,
    StreamTimeoutError,
)
from .models import OrqestraModel, format_validation_error
from .types import ModelCapabilities

_MISSING: Any = ...
"""Default shown in the static ``__init__`` signatures below: "not given" (never evaluated at runtime)."""

__all__ = [
    "DEFAULT_API_KEY_ENV",
    "BudgetSettings",
    "ErrorKind",
    "FallbackSettings",
    "LLMSettings",
    "ModelEntry",
    "ModelRef",
    "ProviderSettings",
    "RetrySettings",
    "RoutingFilter",
    "RoutingSettings",
    "Settings",
    "TelemetrySettings",
    "ToolkitSettings",
    "configure",
    "deep_merge",
    "error_kinds",
    "expand_env",
    "get_settings",
    "infer_provider",
    "load_settings",
    "parse_model_ref",
    "reset_settings",
]

#: Conventional environment variable for each provider's API key, used when the
#: config does not name one. Providers not listed (``ollama``) need no key.
DEFAULT_API_KEY_ENV: dict[str, str] = {
    "openai": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
    "gemini": "GEMINI_API_KEY",
    "google": "GOOGLE_API_KEY",
    "mistral": "MISTRAL_API_KEY",
    "groq": "GROQ_API_KEY",
    "deepseek": "DEEPSEEK_API_KEY",
    "together": "TOGETHER_API_KEY",
    "xai": "XAI_API_KEY",
    "cohere": "COHERE_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
    "moonshot": "MOONSHOT_API_KEY",
    "huggingface": "HF_TOKEN",
    "fireworks": "FIREWORKS_API_KEY",
    "perplexity": "PERPLEXITY_API_KEY",
    "azure_openai": "AZURE_OPENAI_API_KEY",
}

# ============================================================================
# ENVIRONMENT REFERENCES
# ============================================================================

_ENV_REF = re.compile(r"\$\{(?:env:)?([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")
_ESCAPE = "\x00ORQ_DOLLAR\x00"


def _has_env_ref(text: str) -> bool:
    return _ENV_REF.search(text.replace("$${", _ESCAPE)) is not None


def expand_env(text: str, environ: Mapping[str, str] | None = None, *, strict: bool = True) -> str:
    """Replace ``${VAR}``, ``${env:VAR}`` and ``${VAR:-default}`` with environment values.

    ``$${`` is an escape for a literal ``${``. With ``strict=False`` an unset
    variable without a default is left as written instead of raising.

    Raises:
        EnvironmentVariableMissingError: ``strict`` and a variable is unset and has no default.
    """
    env = os.environ if environ is None else environ

    def replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        value = env.get(name)

        if value:
            return value

        if default is not None:
            return default

        if strict:
            raise EnvironmentVariableMissingError(
                env_var=name, hint=f"Set it in your environment, or write ${{{name}:-fallback}} to give it a default."
            )

        return match.group(0)

    return _ENV_REF.sub(replace, text.replace("$${", _ESCAPE)).replace(_ESCAPE, "${")


# ============================================================================
# MODEL REFERENCES
# ============================================================================

_PREFIX_PROVIDERS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("gpt-", "chatgpt-", "o1", "o3", "o4", "text-embedding-", "omni-"), "openai"),
    (("claude",), "anthropic"),
    (("gemini", "gemma-", "text-embedding-004"), "gemini"),
    (("mistral-", "mixtral", "codestral", "ministral", "pixtral"), "mistral"),
    (("deepseek",), "deepseek"),
    (("grok",), "xai"),
    (("command", "embed-"), "cohere"),
)


def infer_provider(model: str) -> str | None:
    """Best-effort provider for a bare model name (``"claude-sonnet-5-5"`` -> ``"anthropic"``), else ``None``."""
    name = model.strip().lower()

    for prefixes, provider in _PREFIX_PROVIDERS:
        if name.startswith(prefixes):
            return provider

    return None


class ModelRef(OrqestraModel):
    """A provider and a model: ``openai:gpt-5``. ``str(ref)`` gives that form back."""

    provider: str
    model: str

    def __str__(self) -> str:
        return f"{self.provider}:{self.model}"


def parse_model_ref(reference: str, *, default_provider: str | None = None) -> ModelRef:
    """Parse ``"provider:model"`` (or a bare model name) into a ``ModelRef``.

    Only the *first* colon separates provider from model, so Ollama tags work:
    ``"ollama:llama3.2:3b"`` is provider ``ollama``, model ``llama3.2:3b``.
    A bare name uses ``default_provider`` or is inferred from its prefix.

    Raises:
        InvalidModelReferenceError: Empty, or the provider cannot be determined.
    """
    text = reference.strip() if isinstance(reference, str) else ""

    if not text:
        raise InvalidModelReferenceError("A model reference cannot be empty.", reference=str(reference))

    provider, sep, model = text.partition(":")

    if sep and provider and model and re.fullmatch(r"[A-Za-z][A-Za-z0-9_.-]*", provider):
        return ModelRef(provider=provider.lower(), model=model)

    chosen = default_provider or infer_provider(text)

    if chosen is None:
        raise InvalidModelReferenceError(
            f"Cannot tell which provider serves {text!r}. Write it as 'provider:model' (for example 'openai:{text}') "
            "or set default_provider.",
            reference=text,
        )

    return ModelRef(provider=chosen.lower(), model=text)


# ============================================================================
# SETTINGS MODELS
# ============================================================================

# While the loader validates, errors must stay pydantic's own so nested ones keep
# their full path (``llm.retry.max_attempts``) and the loader can find the YAML line.
_RAW_ERRORS: contextvars.ContextVar[bool] = contextvars.ContextVar("orqestra_settings_raw_errors", default=False)


class _Section(OrqestraModel):
    """Base for settings sections: failures raise ``ConfigurationError``."""

    validation_error_class = ConfigurationError

    @classmethod
    def _convert_validation_error(cls, exc: ValidationError) -> Exception:
        return exc if _RAW_ERRORS.get() else super()._convert_validation_error(exc)


# ----------------------------------------------------------------------
# Error kinds: the vocabulary of ``retry_on`` and ``fallback.on``
# ----------------------------------------------------------------------

ErrorKind = Literal[
    "rate_limit",
    "timeout",
    "server_error",
    "connection_error",
    "auth_error",
    "context_length",
    "quota",
    "content_policy",
    "capability",
    "stream_error",
    "invalid_response",
]
"""A coarse class of failure, used in config (``retry_on: [rate_limit, timeout]``)."""

_KIND_TABLE: tuple[tuple[type[BaseException], ErrorKind], ...] = (
    (RateLimitError, "rate_limit"),
    (ProviderTimeoutError, "timeout"),
    (StreamTimeoutError, "timeout"),
    (ProviderServerError, "server_error"),
    (ModelLoadingError, "server_error"),
    (ProviderConnectionError, "connection_error"),
    (AuthenticationError, "auth_error"),
    (ContextWindowExceededError, "context_length"),
    (QuotaExceededError, "quota"),
    (ContentPolicyViolationError, "content_policy"),
    (CapabilityMismatchError, "capability"),
    (StreamError, "stream_error"),
    (InvalidResponseError, "invalid_response"),
)


def error_kinds(error: BaseException) -> frozenset[ErrorKind]:
    """The kinds an exception belongs to (empty for errors that are none of them).

    One error can have several: a stream that stalled is both ``timeout`` and ``stream_error``.
    """
    return frozenset(kind for cls, kind in _KIND_TABLE if isinstance(error, cls))


def _kinds_or_auto(value: Any) -> Any:
    if value is None or value == "auto":
        return "auto"

    if isinstance(value, str):
        return (value,)

    return value


# ----------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class ProviderSettings(_Section):
    """Connection defaults shared by every model of one provider (the ``providers:`` section).

    ``type`` makes an OpenAI-compatible service a provider of its own: Groq,
    DeepSeek, Together, vLLM or LM Studio are ``{type: openai, base_url: ...}``.
    ``api_key`` may be an environment reference (``${GROQ_API_KEY}``); resolve it
    with ``Settings.api_key``.
    """

    type: str | None = None
    base_url: str | None = None
    api_key: SecretStr | None = Field(default=None, repr=False)
    organization: str | None = None
    api_version: str | None = None
    region: str | None = None
    timeout: float | None = Field(default=None, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    enabled: bool = True


class ModelEntry(_Section):
    """One model in ``llm.models``: where it runs, how to reach it, and its own overrides.

    ``id`` is the name used everywhere else (``routing.prefer``, ``fallback.order``,
    ``llm.default``, ``oq.chat(model="strong")``); it defaults to ``model``. Fields
    left unset fall back to the ``llm`` section's shared defaults, then to the
    provider's ``providers:`` entry.

    ``input_cost_per_mtok`` / ``output_cost_per_mtok`` (USD per million tokens)
    override the built-in price table, which cost routing and
    ``max_cost_per_request`` use. ``capabilities`` describes a model the SDK does not
    know (a custom vLLM deployment) so capability filtering can still work.
    """

    id: str
    model: str
    type: str | None = None
    base_url: str | None = None
    api_key: SecretStr | None = Field(default=None, repr=False)
    organization: str | None = None
    api_version: str | None = None
    region: str | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    timeout: float | None = Field(default=None, gt=0)
    reasoning: str | None = None
    provider_options: dict[str, dict[str, Any]] = Field(default_factory=dict)
    input_cost_per_mtok: float | None = Field(default=None, ge=0)
    output_cost_per_mtok: float | None = Field(default=None, ge=0)
    capabilities: ModelCapabilities | None = None
    enabled: bool = True

    @model_validator(mode="before")
    @classmethod
    def _default_id(cls, value: Any) -> Any:
        if isinstance(value, Mapping) and not value.get("id") and isinstance(value.get("model"), str):
            return {**value, "id": value["model"]}

        return value

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        if not _ID_RE.match(value):
            raise ValueError(
                f"Model id {value!r} is not valid: use letters, digits, '_', '-' or '.', starting with a letter or digit "
                "(a ':' would be confused with 'provider:model')."
            )

        return value

    @model_validator(mode="after")
    def _check_model(self) -> ModelEntry:
        parse_model_ref(self.model)  # raises InvalidModelReferenceError (a ValueError) if unusable

        return self

    @property
    def ref(self) -> ModelRef:
        """The provider and model this entry points at."""
        return parse_model_ref(self.model)

    @property
    def provider(self) -> str:
        return self.ref.provider


class RoutingFilter(_Section):
    """Candidates failing these checks are skipped *before* any call is made.

    ``capabilities: auto`` drops models that lack what the request needs (tools,
    vision, structured output, enough output tokens); ``off`` disables the check.
    """

    capabilities: Literal["auto", "off"] = "auto"


class RoutingSettings(_Section):
    """Choosing the first model to try (``oq.Routing``).

    Routing applies when a client has several models and a call does not name one. For each request, it
    drops the models that cannot handle it (no image input, no tools, too small an output limit), then
    orders the rest. The first one is tried; the others are the fallbacks, in order.

    Attributes:
        strategy: ``"priority"`` (default) keeps your order. ``"cost"`` tries the model with the cheapest
            estimate for this request first.
        max_cost_per_request: Dollars. Models whose estimate for the request is higher are skipped. The
            estimate counts the prompt and the most the model may write: the call's ``max_tokens``, else the
            model's output limit. Set ``max_tokens`` to keep estimates close to real costs.
        prefer: Model ids allowed to go first, in this order. Every other model is used only as a fallback.
        filter: ``RoutingFilter(capabilities="off")`` turns off the check of what each model can do.

    Example:
        ```python
        import orqestra as oq

        llm = oq.LLM(
            models=["openai:gpt-4o-mini", "gemini:gemini-3.5-flash-lite"],
            routing=oq.Routing(strategy="cost", max_cost_per_request=0.01),
        )
        answer = llm.chat("Hello!")
        print(answer.provider, answer.route_reason)   # which model went first, and why
        ```

        The same in ``llm.yml``:

        ```yaml
        llm:
          routing:
            strategy: cost
            max_cost_per_request: 0.01
        ```
    """

    strategy: Literal["priority", "cost"] = "priority"
    filter: RoutingFilter = Field(default_factory=RoutingFilter)
    max_cost_per_request: float | None = Field(default=None, gt=0)
    prefer: tuple[str, ...] = ()

    if TYPE_CHECKING:
        # Static signature: ``prefer`` may be given as a list; it is stored as a tuple.
        def __init__(
            self,
            *,
            strategy: Literal["priority", "cost", "listed"] = _MISSING,
            filter: RoutingFilter = _MISSING,
            max_cost_per_request: float | None = _MISSING,
            prefer: Sequence[str] = _MISSING,
        ) -> None: ...

    @field_validator("strategy", mode="before")
    @classmethod
    def _strategy(cls, value: Any) -> Any:
        return "priority" if value == "listed" else value


class RetrySettings(_Section):
    """How failed attempts are retried on the *same* model (``oq.Retry``).

    Retry is for failures that can pass: a timeout, a busy or overloaded server, a rate limit, a dropped
    connection. Failures that will not pass on this model (a wrong key, a model that does not exist) are not
    retried; ``Fallback`` moves them to the next model instead. A stream is retried only until its first
    content arrives.

    Attributes:
        max_attempts: All tries, the first included: 3 (default) means one call and up to two retries.
        backoff: How the wait grows: ``"exponential"`` (default; times ``backoff_factor`` each retry),
            ``"linear"`` (``initial_delay`` times the retry number) or ``"fixed"``.
        backoff_factor: The growth for ``"exponential"`` (default 2).
        initial_delay: Seconds before the first retry (default 0.5).
        max_delay: The longest wait, in seconds (default 20).
        jitter: Spreads each wait by up to this fraction, so many clients do not retry at the same moment
            (default 0.2, that is plus or minus 20%). ``True`` is 0.2 and ``False`` is 0.
        respect_retry_after: Wait at least as long as the provider's ``Retry-After`` asks (default ``True``).
        max_retry_after: The longest ``Retry-After`` obeyed, in seconds (default 60).
        retry_on: ``"auto"`` (default) retries the errors that say they can pass. Or a list of error kinds:
            ``"rate_limit"``, ``"timeout"``, ``"server_error"``, ``"connection_error"``, ``"auth_error"``,
            ``"context_length"``, ``"quota"``, ``"content_policy"``, ``"capability"``, ``"stream_error"``,
            ``"invalid_response"``.

    Example:
        ```python
        import orqestra as oq

        llm = oq.LLM("openai:gpt-4o-mini", retry=oq.Retry(max_attempts=5, initial_delay=1, max_delay=30))
        ```

        Only rate limits and timeouts, never anything else:

        ```python
        retry = oq.Retry(retry_on=["rate_limit", "timeout"])
        ```
    """

    max_attempts: int = Field(default=3, ge=1, le=20)
    backoff: Literal["exponential", "linear", "fixed"] = "exponential"
    backoff_factor: float = Field(default=2.0, ge=1)
    initial_delay: float = Field(default=0.5, ge=0)
    max_delay: float = Field(default=20.0, ge=0)
    jitter: float = Field(default=0.2, ge=0, le=1)
    respect_retry_after: bool = True
    max_retry_after: float = Field(default=60.0, ge=0)
    retry_on: tuple[ErrorKind, ...] | Literal["auto"] = "auto"

    @field_validator("jitter", mode="before")
    @classmethod
    def _jitter_flag(cls, value: Any) -> Any:
        if isinstance(value, bool):
            return 0.2 if value else 0.0

        return value

    @field_validator("retry_on", mode="before")
    @classmethod
    def _retry_on(cls, value: Any) -> Any:
        return _kinds_or_auto(value)

    @model_validator(mode="after")
    def _ordered(self) -> RetrySettings:
        if self.max_delay < self.initial_delay:
            raise ValueError("retry.max_delay cannot be smaller than retry.initial_delay.")

        return self

    def should_retry(self, error: BaseException) -> bool:
        """True if ``error`` is of a kind to retry (``auto`` follows the error's own ``retryable`` flag)."""
        if self.retry_on == "auto":
            return bool(getattr(error, "retryable", False))

        return bool(error_kinds(error) & set(self.retry_on))

    def delay_for(self, attempt: int, *, retry_after: float | None = None, random_value: float = 0.5) -> float:
        """Seconds to wait before retry number ``attempt`` (1 = after the first failure).

        The base delay follows ``backoff`` and is capped at ``max_delay``; ``jitter``
        spreads it (``random_value`` in [0, 1) picks the point, 0.5 being the centre, so
        the result is deterministic unless the caller passes ``random.random()``).
        A provider's ``Retry-After`` raises the delay to at least that value, capped at
        ``max_retry_after``.
        """
        if attempt < 1:
            raise ValueError("attempt starts at 1.")

        if self.backoff == "exponential":
            base = self.initial_delay * self.backoff_factor ** (attempt - 1)
        elif self.backoff == "linear":
            base = self.initial_delay * attempt
        else:
            base = self.initial_delay

        base = min(base, self.max_delay)
        delay = min(max(base * (1 + self.jitter * (2 * random_value - 1)), 0.0), self.max_delay)

        if self.respect_retry_after and retry_after is not None:
            delay = max(delay, min(retry_after, self.max_retry_after))

        return delay


class FallbackSettings(_Section):
    """What to try after a model has used up its retries (``oq.Fallback``).

    When a model fails for good, the request moves to the next model, so one provider's outage does not stop
    your application. Fallback applies only when a client has several models and the call does not name
    one. When every model fails, ``FallbackExhaustedError`` lists each failure.

    Attributes:
        enabled: ``False`` turns fallback off: the first model's failure is raised.
        order: ``"priority"`` (default; your order), ``"cost"`` (the next cheapest), or a list of model ids.
        on: ``"auto"`` (default) moves on for the errors that say another model may succeed (a wrong key,
            an unknown model, a refusal, retries used up). Or a list of error kinds, as in ``Retry.retry_on``.
        max_models: The most different models one request may try.
        cooldown: Seconds a model that used up its retries is skipped by later requests (default 0, never).

    Example:
        ```python
        import orqestra as oq

        llm = oq.LLM(
            models=["openai:gpt-4o-mini", "gemini:gemini-3.5-flash-lite", "ollama:llama3.2"],
            fallback=oq.Fallback(max_models=2, cooldown=60),
        )
        answer = llm.chat("Hello!")
        for attempt in answer.attempts:   # every model tried, and what happened
            print(attempt.provider, attempt.status, attempt.error_type)
        ```
    """

    enabled: bool = True
    order: Literal["cost", "priority"] | tuple[str, ...] = "priority"
    on: tuple[ErrorKind, ...] | Literal["auto"] = "auto"
    max_models: int | None = Field(default=None, ge=1)
    cooldown: float = Field(default=0.0, ge=0)

    if TYPE_CHECKING:
        # Static signature: ``order`` and ``on`` may be given as lists; they are stored as tuples.
        def __init__(
            self,
            *,
            enabled: bool = _MISSING,
            order: Literal["cost", "priority", "listed"] | Sequence[str] | None = _MISSING,
            on: Sequence[ErrorKind] | Literal["auto"] | None = _MISSING,
            max_models: int | None = _MISSING,
            cooldown: float = _MISSING,
        ) -> None: ...

    @field_validator("order", mode="before")
    @classmethod
    def _order(cls, value: Any) -> Any:
        if value is None:
            return "priority"

        if value == "listed":
            return "priority"

        if isinstance(value, str) and value not in {"cost", "priority"}:
            return (value,)

        return value

    @field_validator("on", mode="before")
    @classmethod
    def _on(cls, value: Any) -> Any:
        return _kinds_or_auto(value)

    def should_fallback(self, error: BaseException) -> bool:
        """True if ``error`` allows trying another model (and fallback is enabled)."""
        if not self.enabled:
            return False

        if self.on == "auto":
            return bool(getattr(error, "fallback_eligible", False))

        return bool(error_kinds(error) & set(self.on))


class LLMSettings(_Section):
    """The ``llm:`` section: shared defaults, the model list, and routing, retry and fallback policy.

    Example:
        >>> llm:
        ...   temperature: 0.2
        ...   models:
        ...     - {id: cheap, model: deepseek:deepseek-chat}
        ...   routing: {strategy: cost}
        ...   retry: {max_attempts: 3}
        ...   fallback: {order: cost}
    """

    default: str | None = None
    temperature: float | None = Field(default=None, ge=0, le=2)
    top_p: float | None = Field(default=None, gt=0, le=1)
    max_tokens: int | None = Field(default=None, gt=0)
    timeout: float = Field(default=60.0, gt=0)
    models: tuple[ModelEntry, ...] = ()
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    retry: RetrySettings = Field(default_factory=RetrySettings)
    fallback: FallbackSettings = Field(default_factory=FallbackSettings)
    on_all_failed: Literal["raise", "return_error"] = "raise"

    @model_validator(mode="after")
    def _check_references(self) -> LLMSettings:
        ids = [entry.id for entry in self.models]
        duplicates = sorted({i for i in ids if ids.count(i) > 1})

        if duplicates:
            raise ValueError(f"llm.models has duplicate ids: {', '.join(duplicates)}.")

        known = set(ids)
        order = self.fallback.order

        for where, wanted in (
            ("routing.prefer", self.routing.prefer),
            ("fallback.order", () if isinstance(order, str) else order),
        ):
            unknown = [i for i in wanted if i not in known]

            if unknown:
                raise ValueError(f"llm.{where} names unknown model id(s): {', '.join(unknown)}. Known: {', '.join(ids) or 'none'}.")

        if self.default is not None and self.default not in known:
            parse_model_ref(self.default)  # not an id: must at least be a usable provider:model

        return self

    def entry(self, model_id: str) -> ModelEntry | None:
        """The model with this id, if any."""
        for entry in self.models:
            if entry.id == model_id:
                return entry

        return None

    def enabled_models(self) -> list[ModelEntry]:
        return [entry for entry in self.models if entry.enabled]

    def primary_models(self) -> list[ModelEntry]:
        """Candidates for the first attempt: ``routing.prefer`` in that order, else every enabled model."""
        enabled = {entry.id: entry for entry in self.enabled_models()}

        if self.routing.prefer:
            return [enabled[i] for i in self.routing.prefer if i in enabled]

        return list(enabled.values())

    def fallback_only_models(self) -> list[ModelEntry]:
        """Enabled models that are not first-attempt candidates (used only after a failure)."""
        primary = {entry.id for entry in self.primary_models()}

        return [entry for entry in self.enabled_models() if entry.id not in primary]


class BudgetSettings(_Section):
    """Spending limits for every run of a client that does not bring its own budget (all unlimited unless set).

    ``unpriced``: what a cost limit does with a model whose price is unknown: ``block`` the call
    (default) or ``allow`` it, counting its tokens only.
    """

    max_cost_usd: float | None = Field(default=None, ge=0)
    max_input_tokens: int | None = Field(default=None, ge=0)
    max_output_tokens: int | None = Field(default=None, ge=0)
    max_total_tokens: int | None = Field(default=None, ge=0)
    max_llm_calls: int | None = Field(default=None, ge=0)
    max_tool_calls: int | None = Field(default=None, ge=0)
    warn_at: float = Field(default=0.8, gt=0, le=1)
    unpriced: Literal["block", "allow"] = "block"

    @property
    def has_limits(self) -> bool:
        return any(
            value is not None
            for value in (
                self.max_cost_usd,
                self.max_input_tokens,
                self.max_output_tokens,
                self.max_total_tokens,
                self.max_llm_calls,
                self.max_tool_calls,
            )
        )

    def to_budget(self, name: str = "run", *, parent: Budget | None = None) -> Budget:
        """A fresh, empty ``Budget`` with these limits."""
        return Budget(
            max_cost_usd=self.max_cost_usd,
            max_input_tokens=self.max_input_tokens,
            max_output_tokens=self.max_output_tokens,
            max_total_tokens=self.max_total_tokens,
            max_llm_calls=self.max_llm_calls,
            max_tool_calls=self.max_tool_calls,
            warn_at=self.warn_at,
            name=name,
            parent=parent,
            unpriced=self.unpriced,
        )


_DEFAULT_REDACT = ("authorization", "api_key", "apikey", "x-api-key", "password", "secret", "token")


class TelemetrySettings(_Section):
    """What observability data is kept and where it goes.

    ``capture_content`` is **off by default**: events then carry only token counts,
    cost, latency, ids and short previews. Turn it on to store full prompts and
    outputs (needed for debugging and LLM-as-judge, but they may contain personal
    data). ``redact_keys`` names fields masked in any captured payload.
    """

    enabled: bool = True
    capture_content: bool = False
    exporters: tuple[Literal["sqlite", "console", "otlp", "cloud"], ...] = ("sqlite",)
    sqlite_path: str = "~/.orqestra/orqestra.db"
    otlp_endpoint: str | None = None
    otlp_headers: dict[str, str] = Field(default_factory=dict)
    sample_rate: float = Field(default=1.0, ge=0, le=1)
    redact_keys: tuple[str, ...] = _DEFAULT_REDACT
    preview_chars: int = Field(default=500, ge=0)

    def resolved_sqlite_path(self, home: str | os.PathLike[str] | None = None) -> Path:
        """``sqlite_path`` with ``~`` expanded.

        ``home`` is the Orqestra home directory (``$ORQESTRA_HOME``); when given, a
        default-style path under ``~/.orqestra/`` is placed inside it instead.
        """
        prefix = "~/.orqestra/"

        if home is not None and self.sqlite_path.startswith(prefix):
            return Path(home) / self.sqlite_path[len(prefix):]

        return Path(self.sqlite_path).expanduser()


class ToolkitSettings(_Section):
    """Options for one toolkit tool or bundle (the ``toolkit:`` section), e.g. ``toolkit: {tavily: {only: [search]}}``.

    Keys must be environment references (``api_key: ${TAVILY_API_KEY}``), like every key in a config file. An argument
    given in code wins over these; these win over the environment variable.
    """

    api_key: SecretStr | None = Field(default=None, repr=False)
    backend: str | None = None
    base_url: str | None = None
    max_results: int | None = Field(default=None, ge=1, le=100)
    only: list[str] | None = None
    approve: list[str] | None = None
    prefix: bool | None = None
    cost_per_credit: float | None = Field(default=None, ge=0)

    def given(self) -> dict[str, Any]:
        """The options that are set, without the key."""
        return {name: getattr(self, name) for name in self.model_fields_set if name != "api_key"}

    def key(self, environ: Mapping[str, str] | None = None) -> str | None:
        """The key, with its ``${VAR}`` resolved now; ``None`` when not set."""
        if self.api_key is None:
            return None

        return expand_env(self.api_key.get_secret_value(), environ).strip() or None


class Settings(_Section):
    """All Orqestra configuration: models, providers, routing, retry, fallback and budget limits.

    Settings come from ``llm.yml`` (or ``orqestra.yaml``), the environment and code, in that order of rising
    priority. Most applications never build one: ``oq.LLM()`` loads them. Build one with ``load_settings()``
    to read a particular file, or to inspect what is in force. Settings are immutable; ``evolve(...)`` returns
    a changed copy.

    Keys in a settings file must be ``${VARIABLE}`` references; a plain key in a file is refused.

    Example:
        ```python
        import orqestra as oq

        settings = oq.load_settings("llm.yml")
        print(settings.llm.retry.max_attempts, settings.llm.routing.strategy)
        print(settings.resolve_model("fast"))   # the provider and model behind the id "fast"

        llm = oq.LLM(settings=settings)
        ```
    """

    llm: LLMSettings = Field(default_factory=LLMSettings)
    providers: dict[str, ProviderSettings] = Field(default_factory=dict)
    default_provider: str | None = None
    run_timeout: float | None = Field(default=None, gt=0)
    budget: BudgetSettings = Field(default_factory=BudgetSettings)
    telemetry: TelemetrySettings = Field(default_factory=TelemetrySettings)
    toolkit: dict[str, ToolkitSettings] = Field(default_factory=dict)
    source_files: tuple[str, ...] = ()

    # ---------------------------------------------------------------- models
    def resolve_model(self, name: str | None = None) -> ModelRef:
        """Turn a model id, ``provider:model`` or bare model name into a ``ModelRef``.

        ``None`` means ``llm.default``, else the first first-attempt candidate.

        Raises:
            InvalidModelReferenceError: Nothing to resolve, or the provider cannot be determined.
        """
        target = name if name is not None else self.llm.default

        if target is None:
            primary = self.llm.primary_models()

            if not primary:
                raise InvalidModelReferenceError(
                    "No model given and none configured. Pass a model, or list llm.models / set llm.default.",
                    reference="",
                )

            return primary[0].ref

        entry = self.llm.entry(target)

        return entry.ref if entry is not None else parse_model_ref(target, default_provider=self.default_provider)

    def request_defaults(self, name: str | None = None) -> dict[str, Any]:
        """Request fields for a model: the shared ``llm`` defaults, overridden by that model's own.

        Only fields that are set appear. ``name`` may be an id; anything else gets the shared defaults.
        """
        merged: dict[str, Any] = {
            "temperature": self.llm.temperature,
            "top_p": self.llm.top_p,
            "max_tokens": self.llm.max_tokens,
        }
        entry = self.llm.entry(name if name is not None else (self.llm.default or "")) if (name or self.llm.default) else None

        if entry is not None:
            for key in ("temperature", "top_p", "max_tokens", "reasoning"):
                value = getattr(entry, key)

                if value is not None:
                    merged[key] = value

            if entry.provider_options:
                merged["provider_options"] = entry.provider_options

        return {key: value for key, value in merged.items() if value is not None}

    def timeout_for(self, name: str | None = None) -> float:
        """Request timeout in seconds: the model's own, else its provider's, else ``llm.timeout``."""
        target = name if name is not None else self.llm.default
        entry = self.llm.entry(target) if target else None

        if entry is not None and entry.timeout is not None:
            return entry.timeout

        provider = entry.provider if entry is not None else self.resolve_model(name).provider if (name or self.llm.default) else None
        configured = self.provider(provider).timeout if provider else None

        return configured if configured is not None else self.llm.timeout

    # ------------------------------------------------------------- providers
    def provider(self, name: str) -> ProviderSettings:
        """Connection defaults for provider ``name`` (empty if the config does not mention it)."""
        return self.providers.get(name.strip().lower(), ProviderSettings())

    def api_key(
        self,
        target: str,
        *,
        environ: Mapping[str, str] | None = None,
        required: bool = False,
    ) -> str | None:
        """The API key for a model id or a provider name, resolved from the environment *now*.

        Order: the model's own ``api_key``, the provider's ``api_key``, then the
        provider's conventional variable (``OPENAI_API_KEY`` ...).

        Raises:
            MissingCredentialsError: ``required`` and no key could be found.
            EnvironmentVariableMissingError: A configured reference names an unset variable.
        """
        env = os.environ if environ is None else environ
        entry = self.llm.entry(target)
        name = (entry.provider if entry is not None else target).strip().lower()
        provider = self.provider(name)
        kind = (entry.type if entry is not None else None) or provider.type or name

        for secret in (entry.api_key if entry is not None else None, provider.api_key):
            if secret is not None:
                value = expand_env(secret.get_secret_value(), env)

                if value:
                    return value

        fallback_var = DEFAULT_API_KEY_ENV.get(kind) or DEFAULT_API_KEY_ENV.get(name)

        if fallback_var and env.get(fallback_var):
            return env[fallback_var]

        if required:
            raise MissingCredentialsError(provider=name, env_var=fallback_var or "")

        return None

    def expand(self, text: str, *, environ: Mapping[str, str] | None = None) -> str:
        """``expand_env`` for a value taken from this config (for example an OTLP header)."""
        return expand_env(text, environ)

    # ---------------------------------------------------------------- budget
    def new_budget(self, name: str = "run", *, parent: Budget | None = None) -> Budget | None:
        """A fresh ``Budget`` from ``budget``, or ``None`` when no limit is configured."""
        return self.budget.to_budget(name, parent=parent) if self.budget.has_limits else None

    # --------------------------------------------------------------- changes
    def merged(self, overrides: Mapping[str, Any]) -> Settings:
        """A copy with ``overrides`` deep-merged in (nested dicts merge, other values replace)."""
        base = self.to_dict()

        return type(self).from_dict(deep_merge(base, dict(overrides)))


# ============================================================================
# LOADING
# ============================================================================


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge ``override`` into ``base``: nested mappings merge, everything else is replaced."""
    result = dict(base)

    for key, value in override.items():
        current = result.get(key)

        if isinstance(current, Mapping) and isinstance(value, Mapping):
            result[key] = deep_merge(current, value)
        else:
            result[key] = value

    return result


_SECRET_KEY = re.compile(r"^(.*[_-])?(api[_-]?key|secret|password|passwd|token|authorization|credentials?)$", re.IGNORECASE)
_SECRET_VALUE = re.compile(r"^(sk-|sk_|xox[abp]-|ghp_|gho_|AIza|pk_live_|sk_live_)[A-Za-z0-9_\-]{10,}")


def _is_secret_key(key: object) -> bool:
    return isinstance(key, str) and _SECRET_KEY.match(key) is not None


def _walk(node: Any, path: tuple[str | int, ...] = ()) -> Iterator[tuple[tuple[str | int, ...], Any, Any]]:
    """Yield ``(path, key, value)`` for every leaf of a mapping/sequence tree."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            yield from _walk(value, (*path, key))
    elif isinstance(node, Sequence) and not isinstance(node, (str, bytes)):
        for index, value in enumerate(node):
            yield from _walk(value, (*path, index))
    else:
        yield path, path[-1] if path else None, node


def _dotted(path: Sequence[str | int]) -> str:
    out = ""

    for part in path:
        out += f"[{part}]" if isinstance(part, int) else (f".{part}" if out else str(part))

    return out


def _check_secrets(data: Any, file: str, root: yaml.Node | None) -> None:
    """Refuse plaintext secrets (by field name, or by a recognisable key format)."""
    for path, key, value in _walk(data):
        if not isinstance(value, str) or not value.strip():
            continue

        looks_secret = _SECRET_VALUE.match(value) is not None
        named_secret = _is_secret_key(key) and not _has_env_ref(value)

        if looks_secret or named_secret:
            raise SecretInConfigError(field=_dotted(path), path=file, line=_node_line(root, path))


def _expand_tree(node: Any, environ: Mapping[str, str], key: object = None) -> Any:
    """Expand ``${VAR}`` in every string except secret fields (those stay lazy)."""
    if isinstance(node, Mapping):
        return {k: _expand_tree(v, environ, k) for k, v in node.items()}

    if isinstance(node, list):
        return [_expand_tree(v, environ, key) for v in node]

    if isinstance(node, str) and not _is_secret_key(key):
        return expand_env(node, environ)

    return node


def _node_line(root: yaml.Node | None, path: Sequence[str | int]) -> int | None:
    """1-based line of the deepest part of ``path`` found in the YAML tree."""
    node, line = root, None

    for part in path:
        if isinstance(node, yaml.MappingNode):
            for key_node, value_node in node.value:
                if isinstance(key_node, yaml.ScalarNode) and key_node.value == str(part):
                    node, line = value_node, key_node.start_mark.line + 1

                    break
            else:
                break
        elif isinstance(node, yaml.SequenceNode) and isinstance(part, int) and part < len(node.value):
            node = node.value[part]
            line = node.start_mark.line + 1
        else:
            break

    return line


class _ConfigLoader(yaml.SafeLoader):
    """YAML where only ``true`` / ``false`` are booleans.

    Plain YAML 1.1 reads ``on``, ``off``, ``yes`` and ``no`` as booleans, so a key
    such as ``fallback: {on: [...]}`` would silently become ``True: [...]``.
    """


_BOOL_TAG = "tag:yaml.org,2002:bool"
_ConfigLoader.yaml_implicit_resolvers = {
    first: [(tag, pattern) for tag, pattern in resolvers if tag != _BOOL_TAG]
    for first, resolvers in yaml.SafeLoader.yaml_implicit_resolvers.items()
}
_ConfigLoader.add_implicit_resolver(_BOOL_TAG, re.compile(r"^(?:true|True|TRUE|false|False|FALSE)$"), list("tTfF"))


def _read_yaml(path: Path) -> tuple[dict[str, Any], yaml.Node | None]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ConfigFileError(f"Cannot read the file: {exc.strerror or exc}.", path=str(path)) from exc

    try:
        root = yaml.compose(text, Loader=_ConfigLoader)
        data = yaml.load(text, Loader=_ConfigLoader)
    except yaml.YAMLError as exc:
        mark = getattr(exc, "problem_mark", None)
        problem = getattr(exc, "problem", None) or "invalid YAML"

        raise ConfigFileError(
            f"YAML syntax error: {problem}.", path=str(path), line=mark.line + 1 if mark is not None else None
        ) from exc

    if data is None:
        return {}, root

    if not isinstance(data, dict):
        raise ConfigFileError("The top level of a config file must be a mapping of settings.", path=str(path), line=1)

    return data, root


def _env_overrides(environ: Mapping[str, str]) -> dict[str, Any]:
    """``ORQESTRA_RETRY__MAX_ATTEMPTS=5`` -> ``{"retry": {"max_attempts": 5}}``."""
    result: dict[str, Any] = {}
    skip = {"ORQESTRA_CONFIG", "ORQESTRA_HOME"}

    for name, raw in environ.items():
        if not name.startswith("ORQESTRA_") or name in skip or len(name) == len("ORQESTRA_"):
            continue

        parts = [part for part in name[len("ORQESTRA_"):].lower().split("__") if part]

        try:
            value: Any = yaml.load(raw, Loader=_ConfigLoader) if raw != "" else None
        except yaml.YAMLError:
            value = raw

        node = result

        for part in parts[:-1]:
            child = node.get(part)

            if not isinstance(child, dict):
                child = node[part] = {}

            node = child

        node[parts[-1]] = value

    return result


_PROJECT_FILES = ("orqestra.yaml", "orqestra.yml", ".orqestra.yaml", "llm.yaml", "llm.yml")


def _user_dir(environ: Mapping[str, str]) -> Path | None:
    """``$ORQESTRA_HOME``, else ``~/.orqestra``; ``None`` where there is no home folder (some containers and cloud functions)."""
    if environ.get("ORQESTRA_HOME"):
        return Path(environ["ORQESTRA_HOME"]).expanduser()

    try:
        return Path.home() / ".orqestra"
    except RuntimeError:
        return None


def _discover(environ: Mapping[str, str], cwd: Path, home: Path | None) -> tuple[list[Path], bool]:
    """Config files to load, lowest precedence first, and whether the last one was named explicitly."""
    files: list[Path] = []
    user = home / "config.yaml" if home is not None else None

    if user is not None and user.is_file():
        files.append(user)

    named = environ.get("ORQESTRA_CONFIG")

    if named:
        return [*files, Path(named).expanduser()], True

    for directory in (cwd, *cwd.parents):
        found = [directory / name for name in _PROJECT_FILES if (directory / name).is_file()]

        if found:
            return [*files, *found], False

    return files, False


def load_settings(
    path: str | os.PathLike[str] | None = None,
    *,
    overrides: Mapping[str, Any] | None = None,
    environ: Mapping[str, str] | None = None,
    search: bool = True,
    cwd: str | os.PathLike[str] | None = None,
    home: str | os.PathLike[str] | None = None,
) -> Settings:
    """Build ``Settings`` from files, environment and overrides (see the module docstring).

    Args:
        path: A config file to use instead of searching. It must exist.
        overrides: Highest-precedence values, deep-merged over everything else.
        environ: Environment to read (defaults to ``os.environ``); pass a dict in tests.
        search: Look for user and project files. ``False`` skips discovery (an
            explicit ``path`` is still loaded).
        cwd, home: Where project discovery starts and where the user config lives
            (``$ORQESTRA_HOME`` or ``~/.orqestra``); for tests.

    Raises:
        ConfigFileError: Unreadable or malformed file, unknown field, wrong type.
        SecretInConfigError: A plaintext secret in a file.
        EnvironmentVariableMissingError: ``${VAR}`` in a file names an unset variable with no default.
    """
    env: Mapping[str, str] = os.environ if environ is None else environ
    base_dir = Path(cwd) if cwd is not None else Path.cwd()
    home_dir = Path(home) if home is not None else _user_dir(env)

    explicit = path is not None
    files: list[Path]

    if path is not None:
        files = [Path(path).expanduser()]
    elif search:
        files, explicit = _discover(env, base_dir, home_dir)
    else:
        files = []

    merged: dict[str, Any] = {}
    trees: list[tuple[str, yaml.Node | None]] = []
    used: list[str] = []

    for index, file in enumerate(files):
        if not file.is_file():
            if explicit and index == len(files) - 1:
                raise ConfigFileError("The config file does not exist.", path=str(file))

            continue

        data, root = _read_yaml(file)
        _check_secrets(data, str(file), root)

        try:
            data = _expand_tree(data, env)
        except EnvironmentVariableMissingError as exc:
            raise ConfigFileError(f"{exc.message}", path=str(file)) from exc

        merged = deep_merge(merged, data)
        trees.append((str(file), root))
        used.append(str(file))

    merged = deep_merge(merged, _env_overrides(env))

    if overrides:
        merged = deep_merge(merged, dict(overrides))

    merged["source_files"] = tuple(used)

    token = _RAW_ERRORS.set(True)

    try:
        return Settings.model_validate(merged)
    except ValidationError as invalid:
        first = invalid.errors()[0]
        loc = tuple(first["loc"])
        file_name, line = "", None

        for name, root in reversed(trees):
            found = _node_line(root, loc)

            if found is not None:
                file_name, line = name, found

                break

        message = format_validation_error(invalid)

        if not file_name and not trees:
            message += " (from environment or overrides)"

        raise ConfigFileError(message, path=file_name, line=line) from invalid
    finally:
        _RAW_ERRORS.reset(token)


# ============================================================================
# GLOBAL SETTINGS
# ============================================================================

_lock = threading.Lock()
_current: Settings | None = None


def get_settings() -> Settings:
    """The process-wide settings, loaded on first use (and cached)."""
    global _current

    with _lock:
        if _current is None:
            _current = load_settings()

        return _current


def configure(settings: Settings | None = None, **overrides: Any) -> Settings:
    """Replace or adjust the process-wide settings.

    ``configure(my_settings)`` installs a ``Settings`` object;
    ``configure(llm={"default": "strong"}, budget={"max_cost_usd": 1})`` deep-merges
    changes into the current (or freshly loaded) settings.
    """
    global _current

    with _lock:
        base = settings if settings is not None else (_current if _current is not None else load_settings())
        _current = base.merged(overrides) if overrides else base

        return _current


def reset_settings() -> None:
    """Forget the cached settings so the next ``get_settings()`` reloads them (for tests)."""
    global _current

    with _lock:
        _current = None
