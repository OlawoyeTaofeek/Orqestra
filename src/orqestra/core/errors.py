"""Typed errors shared by every Orqestra module and provider adapter.

Design rules (every class follows them):

* **One contract.** Adapters catch provider-native exceptions and raise one of
  these, so agent loops, middleware and applications never depend on a vendor SDK.
* **Retry semantics live on the error.** `error.retryable` tells middleware
  whether repeating the *same* request can succeed. Callers never guess.
* **Fallback semantics live on the error too.** `error.fallback_eligible` tells
  the router whether a *different* model or provider may succeed even though
  retrying this one will not (an expired key, an empty balance, a retired model,
  a context window another model exceeds). Use `is_fallback_eligible(error)`.
* **Machine-readable.** Each class has a stable `code` and a `to_dict()` for
  HTTP APIs, dashboards and logs. `provider_code` is the *provider's own* code
  (e.g. OpenAI's "insufficient_quota"). `raw_error` (the original exception) is
  kept for debugging but is never serialised, because it can echo prompts or keys.
* **Safe to pickle and copy.** `message` is always the first positional
  argument and every other field is keyword-only with a default, so errors
  survive Celery, multiprocessing and `copy.deepcopy`. Foreign exceptions
  (`raw_error`, and any non-Orqestra exception held in another field) are
  *dropped* when an error is pickled or copied, because vendor exceptions often
  hold sockets or responses that cannot be pickled. Everything else survives.
* **`status_code` is the HTTP status actually received**, or `None` when the
  failure happened before any response (timeouts, connection errors).

Hierarchy::

    OrqestraError
    ├── ConfigurationError
    │   ├── ProviderNotInstalledError
    │   ├── UnknownProviderError
    │   ├── ProviderAlreadyRegisteredError
    │   ├── EnvironmentVariableMissingError
    │   ├── MissingCredentialsError
    │   ├── ConfigFileError
    │   ├── SecretInConfigError            (plaintext secret in a config file)
    │   ├── ExpressionError                (invalid {{ }} expression)
    │   ├── ToolDefinitionError            (a @tool is defined incorrectly)
    │   ├── PricingUnavailableError        (no price data: cost routing/tracking impossible)
    │   └── ConfigResolutionError          (also a ValueError)
    │       ├── InvalidModelReferenceError
    │       ├── ConfigurationReferenceError
    │       └── ConfigurationReferenceCycleError
    ├── ProviderError                      (anything involving an upstream service)
    │   ├── AuthenticationError            (401)
    │   │   ├── CredentialsExpiredError
    │   │   └── PermissionDeniedError      (403)
    │   │       ├── RegionNotSupportedError
    │   │       └── AccountDisabledError
    │   ├── InvalidRequestError            (400, never retry)
    │   │   ├── InvalidMessageError        (local: malformed message input; also a ValueError)
    │   │   ├── ConversationError          (local: orphaned tool calls/results; also a ValueError)
    │   │   ├── CapabilityMismatchError    (local: model lacks a capability)
    │   │   │   └── UnsupportedFeatureError
    │   │   ├── UnsupportedParameterError  (e.g. temperature on a reasoning model)
    │   │   ├── UnsupportedMediaError      (unreadable / unsupported image, audio, PDF)
    │   │   ├── NotFoundError              (404)
    │   │   │   └── ModelNotFoundError
    │   │   │       └── ModelDeprecatedError   (retired / sunset model)
    │   │   ├── ConflictError              (409, retryable: SDKs retry it by default)
    │   │   ├── UnprocessableEntityError   (422)
    │   │   ├── ContextWindowExceededError
    │   │   ├── PayloadTooLargeError       (413)
    │   │   └── ContentPolicyViolationError
    │   ├── RateLimitError                 (429, retryable)
    │   ├── QuotaExceededError             (402/429, NOT retryable: billing/credits)
    │   ├── ProviderTimeoutError           (retryable)
    │   ├── ProviderConnectionError        (retryable)
    │   ├── ProviderServerError            (5xx, retryable)
    │   │   └── ServiceUnavailableError    (503/529 overloaded, retryable)
    │   ├── ModelLoadingError              (retryable)
    │   ├── InvalidResponseError           (malformed provider reply)
    │   ├── OutputTruncatedError           (stopped at max output tokens)
    │   ├── StreamError                    (retryable)
    │   │   └── StreamInterruptedError
    │   │       └── StreamTimeoutError
    │   ├── EmbeddingError
    │   ├── RerankError
    │   └── VectorStoreError
    │       ├── CollectionNotFoundError
    │       ├── DimensionMismatchError
    │       └── VectorStoreConnectionError (retryable)
    ├── StructuredOutputError
    ├── GuardrailViolationError
    ├── HookError                          (a hook crashed, timed out or returned something invalid)
    ├── ToolError
    │   ├── ToolNotFoundError
    │   ├── ToolArgumentsError
    │   ├── ToolExecutionError
    │   ├── ToolTimeoutError               (retryable)
    │   ├── ToolPermissionDeniedError
    │   ├── ToolOutcomeUnknownError        (side-effecting tool may or may not have acted; never re-run blindly)
    │   └── ToolFatalError                 (stops the whole run; never fed back to the model)
    ├── AgentError
    │   ├── MaxIterationsExceededError
    │   ├── LoopDetectedError              (the model keeps repeating the same tool call)
    │   ├── AgentNotFoundError
    │   ├── AgentTimeoutError
    │   └── HandoffError                   (too many handoffs, or the same agent entered too often)
    ├── FlowError
    │   ├── FlowValidationError            (build time: cycle, missing dependency)
    │   ├── FlowStepError                  (a step failed)
    │   └── CompensationError              (a rollback step failed: needs manual attention)
    ├── RunError                           (durable runs, journal, resume)
    │   ├── RunNotFoundError
    │   ├── RunStateError                  (e.g. resuming a completed run)
    │   └── ApprovalError
    │       ├── ApprovalNotFoundError
    │       └── ApprovalExpiredError
    ├── StorageError                       (journal, memory and trace stores)
    │   ├── StorageConnectionError         (retryable)
    │   └── SessionConflictError           (a conversation changed since it was read)
    ├── SerializationError
    │   └── SchemaVersionError             (record written by a newer SDK)
    ├── ExporterError                      (tracing/telemetry export; retryable, never breaks the app)
    ├── BudgetExceededError
    ├── RetryExhaustedError                (every retry attempt failed)
    ├── FallbackExhaustedError             (every fallback model failed)
    ├── RoutingError                       (no provider could be selected)
    ├── CircuitBreakerOpenError            (retryable after a delay)
    ├── OperationCancelledError
    ├── IngestionError
    │   ├── ParsingError
    │   │   └── EncryptedDocumentError
    │   ├── UnsupportedFileTypeError
    │   ├── DocumentTooLargeError
    │   ├── EmptyDocumentError
    │   ├── ChunkingError
    │   ├── ExtractionError
    │   └── ClassificationError
    ├── IndexingError
    ├── RetrievalError
    └── MCPError
        ├── MCPConnectionError             (retryable)
        ├── MCPTimeoutError                (retryable)
        ├── MCPProtocolError
        ├── MCPAuthenticationError
        └── MCPServerNotFoundError

Aliases (same class, alternative name, so ``except`` works with either)::

    ContextLengthExceededError = ContextWindowExceededError
    ContentFilterError         = ContentPolicyViolationError
    ServerError                = ProviderServerError
    ProviderAPIError           = ProviderError
    RequestTooLargeError       = PayloadTooLargeError
    OverloadedError            = ServiceUnavailableError

    # Names from the OpenAI / Anthropic / Together / Groq Python SDKs, so code
    # written against them keeps working:
    BadRequestError            = InvalidRequestError
    InternalServerError        = ProviderServerError
    APIConnectionError         = ProviderConnectionError
    APITimeoutError            = ProviderTimeoutError
    APIStatusError             = ProviderError
    APIError                   = ProviderError

    # Names used by Orqestra's own tool and agent API:
    Denied                     = ToolPermissionDeniedError
    Fatal                      = ToolFatalError
    MaxStepsError              = MaxIterationsExceededError

Writing an adapter
------------------
The shortest path: catch whatever the vendor SDK raises and call
``error_from_exception(exc, provider="openai", model=model)``. It understands the
OpenAI / Anthropic / Gemini / botocore (Bedrock) / httpx / aiohttp exception shapes (status, body
code, headers, request id) and the builtin timeout and connection errors.

If you have already parsed the failure yourself, call ``error_from_response(...)``
with the message, HTTP status, the provider's own error code, request id and
``retry_after_from_headers(headers)``. The provider's code wins over the status
(unless the code is a generic one such as ``invalid_request_error`` and the
status is more specific), then the status, then message heuristics. Teach it a
new code with ``register_error_code("my_code", SomeError)``.

Retry middleware only needs ``is_retryable(error)``; the router's fallback logic
only needs ``is_fallback_eligible(error)``.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from typing import Any, ClassVar, Literal, TypedDict, Unpack

__all__ = [
    "OrqestraError",
    # configuration
    "ConfigurationError", "ProviderNotInstalledError", "UnknownProviderError",
    "ProviderAlreadyRegisteredError", "EnvironmentVariableMissingError",
    "MissingCredentialsError", "ConfigFileError", "ConfigResolutionError",
    "InvalidModelReferenceError", "ConfigurationReferenceError",
    "ConfigurationReferenceCycleError", "SecretInConfigError", "ExpressionError",
    "ToolDefinitionError", "PricingUnavailableError",
    # providers
    "ProviderError", "AuthenticationError", "CredentialsExpiredError", "PermissionDeniedError",
    "RegionNotSupportedError", "AccountDisabledError",
    "InvalidRequestError", "InvalidMessageError", "ConversationError", "CapabilityMismatchError",
    "UnsupportedFeatureError", "UnsupportedParameterError", "UnsupportedMediaError",
    "NotFoundError", "ModelNotFoundError", "ModelDeprecatedError", "ConflictError",
    "UnprocessableEntityError", "ContextWindowExceededError", "PayloadTooLargeError",
    "ContentPolicyViolationError", "RateLimitError", "QuotaExceededError",
    "ProviderTimeoutError", "ProviderConnectionError", "ProviderServerError", "ServiceUnavailableError",
    "ModelLoadingError", "InvalidResponseError", "OutputTruncatedError", "StreamError",
    "StreamInterruptedError", "StreamTimeoutError", "EmbeddingError", "RerankError",
    "VectorStoreError", "CollectionNotFoundError", "DimensionMismatchError", "VectorStoreConnectionError",
    # aliases
    "ContextLengthExceededError", "ContentFilterError", "ServerError", "ProviderAPIError",
    "RequestTooLargeError", "OverloadedError",
    "BadRequestError", "InternalServerError", "APIConnectionError", "APITimeoutError",
    "APIStatusError", "APIError",
    "Denied", "Fatal", "MaxStepsError",
    # others
    "StructuredOutputError", "GuardrailViolationError", "HookError",
    "ToolError", "ToolNotFoundError", "ToolArgumentsError", "ToolExecutionError",
    "ToolTimeoutError", "ToolPermissionDeniedError", "ToolOutcomeUnknownError", "ToolFatalError",
    "AgentError", "MaxIterationsExceededError", "LoopDetectedError", "AgentNotFoundError", "AgentTimeoutError", "HandoffError", "FeatureNotBuiltError",
    "BudgetExceededError", "RetryExhaustedError", "FallbackExhaustedError", "RoutingError",
    "CircuitBreakerOpenError", "OperationCancelledError",
    "FlowError", "FlowValidationError", "FlowStepError", "CompensationError",
    "RunError", "RunNotFoundError", "RunStateError", "ApprovalError",
    "ApprovalNotFoundError", "ApprovalExpiredError", "ApprovalDeferred",
    "StorageError", "StorageConnectionError", "SessionConflictError", "SerializationError", "SchemaVersionError",
    "ExporterError",
    "IngestionError", "ParsingError", "EncryptedDocumentError", "UnsupportedFileTypeError",
    "DocumentTooLargeError", "EmptyDocumentError", "ChunkingError", "ExtractionError",
    "ClassificationError", "IndexingError", "RetrievalError",
    "MCPError", "MCPConnectionError", "MCPTimeoutError", "MCPProtocolError",
    "MCPAuthenticationError", "MCPServerNotFoundError",
    # helpers
    "error_from_exception", "error_from_response", "error_from_status", "is_retryable",
    "is_fallback_eligible",
    "parse_retry_after", "retry_after_from_headers", "register_error_code", "PROVIDER_ERROR_CODES",
]


# =============================================================================
# Base
# =============================================================================


def _picklable_state(state: Mapping[str, Any]) -> dict[str, Any]:
    """Instance state that is safe to pickle or copy.

    Drops ``raw_error`` and any *foreign* exception (one that is not an
    ``OrqestraError``), including inside lists and tuples, because vendor
    exceptions frequently hold sockets, responses or locks.
    """

    def keep(value: Any) -> bool:
        return not isinstance(value, BaseException) or isinstance(value, OrqestraError)

    cleaned: dict[str, Any] = {}

    for key, value in state.items():
        if key == "raw_error":
            continue

        if isinstance(value, list):
            value = [item for item in value if keep(item)]
        elif isinstance(value, tuple):
            value = tuple(item for item in value if keep(item))
        elif not keep(value):
            continue

        cleaned[key] = value

    return cleaned


def _error_summary(error: BaseException | None) -> dict[str, Any] | None:
    """JSON-safe summary of an error. Foreign exceptions expose only their type."""

    if error is None:
        return None

    if isinstance(error, OrqestraError):
        return error.to_dict()

    return {"type": type(error).__name__}


class OrqestraError(Exception):
    """Base class for every error raised by Orqestra.

    Catch this to handle any SDK failure in one place.

    Attributes:
        message: Human-readable description (also the body of `str(error)`).
        code: Stable machine-readable identifier. Safe to match on in clients.
        retryable: Whether retrying the identical request may succeed.
        fallback_eligible: Whether trying a *different* model or provider may
            succeed. Independent of `retryable`: an expired key or an empty
            balance is not retryable, but another provider's key may work.
    """

    code: ClassVar[str] = "orqestra_error"
    default_message: ClassVar[str] = "An Orqestra error occurred."
    retryable: bool = False
    fallback_eligible: bool = False

    def __init__(self, message: str | None = None) -> None:
        self.message = message or self.default_message
        super().__init__(self.message)

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary for APIs and logs. Never includes `raw_error`."""
        return {
            "type": type(self).__name__,
            "code": self.code,
            "message": self.message,
            "retryable": self.retryable,
            "fallback_eligible": self.fallback_eligible,
        }

    def __reduce__(self) -> tuple[Any, ...]:
        # ``(cls, args, state)``: rebuilt from the message, then the remaining
        # fields are restored. See ``_picklable_state`` for what is dropped.
        return (type(self), self.args, _picklable_state(self.__dict__))

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.message!r})"


# =============================================================================
# Configuration
# =============================================================================

class ConfigurationError(OrqestraError):
    """Configuration is missing, invalid or inconsistent. Fix the setup, don't retry."""

    code = "configuration_error"
    default_message = "Invalid or missing configuration."


class ProviderNotInstalledError(ConfigurationError):
    """A provider's optional dependency is not installed.

    Orqestra keeps its core light; each provider SDK is an extra
    (`pip install 'orqestra[openai]'`).
    """

    code = "provider_not_installed"

    def __init__(
        self,
        message: str | None = None,
        *,
        provider: str = "",
        package: str = "",
        install_command: str | None = None,
    ) -> None:
        self.provider = provider
        self.package = package
        self.install_command = install_command or (
            f"pip install 'orqestra[{provider}]'" if provider else (f"pip install {package}" if package else "")
        )
        text = f"Provider '{provider}' requires the package '{package}', which is not installed."
        if self.install_command:
            text += f" Install it with: {self.install_command}"
            if install_command is None and provider:
                text += f" (or: uv add 'orqestra[{provider}]')"
        super().__init__(message or text)

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "provider": self.provider,
            "package": self.package,
            "install_command": self.install_command,
        }


class UnknownProviderError(ConfigurationError):
    """No provider (or other plug-in) is registered under that name.

    Usually a typo, or a custom adapter that was never `register()`-ed.
    """

    code = "unknown_provider"

    def __init__(
        self,
        message: str | None = None,
        *,
        name: str = "",
        kind: str = "provider",
        available: Sequence[str] = (),
    ) -> None:
        self.name = name
        self.kind = kind
        self.available = sorted(available)
        text = f"Unknown {kind} '{name}'."
        if self.available:
            text += f" Available: {', '.join(self.available)}."
        super().__init__(message or text)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "name": self.name, "kind": self.kind, "available": self.available}


class ProviderAlreadyRegisteredError(ConfigurationError):
    """A provider (or other plug-in) is already registered under that name.

    Choose a different name, or unregister the existing one first.
    """

    code = "provider_already_registered"

    def __init__(self, message: str | None = None, *, name: str = "", kind: str = "provider") -> None:
        self.name = name
        self.kind = kind
        super().__init__(
            message or f"A {kind} named '{name}' is already registered. Choose another name or unregister it first."
        )

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "name": self.name, "kind": self.kind}


class EnvironmentVariableMissingError(ConfigurationError):
    """A required environment variable is not set (and no explicit value was passed)."""

    code = "environment_variable_missing"

    def __init__(
        self,
        message: str | None = None,
        *,
        env_var: str = "",
        provider: str = "",
        hint: str = "",
    ) -> None:
        self.env_var = env_var
        self.provider = provider
        text = f"Environment variable '{env_var}' is required"
        text += f" for provider '{provider}'" if provider else ""
        text += " but is not set."
        text += f" {hint}" if hint else ""
        super().__init__(message or text)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "env_var": self.env_var, "provider": self.provider}


class MissingCredentialsError(ConfigurationError):
    """No credentials were found for a provider, anywhere (argument, config,
    environment, secret manager). Raised locally, before any network call, so the
    user gets a clear setup error instead of a provider 401."""

    code = "missing_credentials"

    def __init__(self, message: str | None = None, *, provider: str = "", env_var: str = "") -> None:
        self.provider = provider
        self.env_var = env_var
        text = f"No credentials found for provider '{provider}'." if provider else "No credentials found."
        if env_var:
            text += f" Set {env_var} or pass the key explicitly."
        super().__init__(message or text)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "provider": self.provider, "env_var": self.env_var}


class ConfigFileError(ConfigurationError):
    """A configuration file (YAML, TOML, JSON...) is malformed or breaks the schema."""

    code = "config_file_invalid"

    def __init__(
        self,
        message: str | None = None,
        *,
        path: str = "",
        line: int | None = None,
    ) -> None:
        self.path = path
        self.line = line
        text = message or "Configuration file is invalid."
        if path and f"[{path}]" not in text:
            text = f"[{path}] {text}"
        if line and f"(line {line})" not in text:
            text = f"{text} (line {line})"
        super().__init__(text)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "path": self.path, "line": self.line}


class ConfigResolutionError(ConfigurationError, ValueError):
    """Configuration resolution failed (model references, config references).

    Also a ``ValueError``, so existing ``except ValueError`` handlers keep working,
    and an ``OrqestraError``, so ``except OrqestraError`` now catches it too.
    """

    code = "config_resolution_failed"
    default_message = "Configuration could not be resolved."


class InvalidModelReferenceError(ConfigResolutionError):
    """A provider/model reference is malformed (expected ``provider:model``)."""

    code = "invalid_model_reference"
    default_message = "Invalid model reference. Expected 'provider:model'."

    def __init__(self, message: str | None = None, *, reference: str = "") -> None:
        self.reference = reference
        text = message or (
            f"Invalid model reference {reference!r}. Expected 'provider:model'." if reference else None
        )
        super().__init__(text)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "reference": self.reference}


class ConfigurationReferenceError(ConfigResolutionError):
    """A configuration reference points at something that does not exist."""

    code = "configuration_reference_unresolved"
    default_message = "A configuration reference could not be resolved."

    def __init__(self, message: str | None = None, *, reference: str = "", path: str = "") -> None:
        self.reference = reference
        self.path = path
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "reference": self.reference, "path": self.path}


class ConfigurationReferenceCycleError(ConfigResolutionError):
    """Configuration references form a cycle (``a -> b -> a``)."""

    code = "configuration_reference_cycle"
    default_message = "Configuration references form a cycle."

    def __init__(self, message: str | None = None, *, cycle: Sequence[str] = ()) -> None:
        self.cycle = list(cycle)
        text = message or (
            f"Configuration references form a cycle: {' -> '.join(self.cycle)}." if self.cycle else None
        )
        super().__init__(text)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "cycle": self.cycle}


class SecretInConfigError(ConfigurationError):
    """A secret was written in plain text in a configuration file.

    Config files get committed to git, so Orqestra refuses to load one that holds
    an API key, token or password directly. Use an environment reference such as
    ``${OPENAI_API_KEY}``. The secret's *value* is never put in the message or in
    `to_dict()`; `field` is the dotted path of the offending field
    (``llm.models[0].api_key``).
    """

    code = "secret_in_config"

    def __init__(
        self,
        message: str | None = None,
        *,
        field: str = "",
        path: str = "",
        line: int | None = None,
    ) -> None:
        self.field = field
        self.path = path
        self.line = line
        where = f"'{field}'" if field else "A field"
        text = message or f"{where} holds a plaintext secret. Use an environment reference such as ${{ENV_VAR}} instead."
        if path and f"[{path}]" not in text:
            text = f"[{path}] {text}"
        if line and f"(line {line})" not in text:
            text = f"{text} (line {line})"
        super().__init__(text)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "field": self.field, "path": self.path, "line": self.line}


class ExpressionError(ConfigurationError):
    """A ``{{ ... }}`` expression in a config or flow definition is invalid or not
    allowed (Orqestra evaluates a restricted language, never ``eval``).

    `expression` is the offending text, `reason` says what is wrong, and `column`
    points at it when known.
    """

    code = "expression_invalid"
    default_message = "An expression in the configuration is invalid."

    def __init__(
        self,
        message: str | None = None,
        *,
        expression: str = "",
        reason: str = "",
        column: int | None = None,
    ) -> None:
        self.expression = expression
        self.reason = reason
        self.column = column
        text = message
        if text is None and expression:
            text = f"Invalid expression {expression!r}" + (f": {reason}." if reason else ".")
        super().__init__(text)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "expression": self.expression, "reason": self.reason, "column": self.column}


class ToolDefinitionError(ConfigurationError):
    """A tool is defined incorrectly: a parameter without a type hint, a type that
    cannot be expressed as a JSON schema, a name providers reject. Raised when the
    tool is declared or registered, never in the middle of an agent run (compare
    `ToolArgumentsError`, which is about what the *model* sent)."""

    code = "tool_definition_invalid"
    default_message = "A tool is defined incorrectly."

    def __init__(self, message: str | None = None, *, tool_name: str = "", parameter: str = "") -> None:
        self.tool_name = tool_name
        self.parameter = parameter
        text = message
        if text is None and tool_name:
            text = f"Tool '{tool_name}' is defined incorrectly."
            text += f" Check parameter '{parameter}'." if parameter else ""
        super().__init__(text)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "tool_name": self.tool_name, "parameter": self.parameter}


class PricingUnavailableError(ConfigurationError):
    """No price data exists for a model, so cost-based routing and cost tracking
    cannot work for it. Add the model to its provider's ``models.json`` or set a
    price override."""

    code = "pricing_unavailable"
    default_message = "No pricing data is available for this model."

    def __init__(self, message: str | None = None, *, provider: str = "", model: str = "") -> None:
        self.provider = provider
        self.model = model
        reference = ":".join(part for part in (provider, model) if part)
        text = message
        if text is None and reference:
            text = (
                f"No pricing data for '{reference}'. Cost-based routing and cost tracking "
                "need it: add the model to the provider's models.json or set a price override."
            )
        super().__init__(text)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "provider": self.provider, "model": self.model}


# =============================================================================
# Upstream providers: base
# =============================================================================


class ProviderError(OrqestraError):
    """Something went wrong talking to (or inside) an upstream service.

    Attributes:
        provider: Adapter name, e.g. "openai".
        model: Model identifier involved, if known.
        status_code: HTTP status received, or None if no response arrived.
        request_id: The provider's own request id: quote it in support tickets.
        retry_after: Seconds the provider asked you to wait (429 and 503 usually).
        provider_code: The provider's own error code/type, e.g. "insufficient_quota".
        raw_error: The original exception, for debugging. Never serialised, and
            dropped when the error is pickled or copied. When it is an exception
            it is also set as ``__cause__``, so tracebacks chain automatically.

    `str(error)` is prefixed with the provider and status when known:
    ``[OPENAI HTTP 429] Rate limit reached...``; `error.message` stays clean.
    """

    code = "provider_error"
    default_message = "The provider returned an error."

    def __init__(
        self,
        message: str | None = None,
        *,
        provider: str = "",
        model: str = "",
        status_code: int | None = None,
        retryable: bool | None = None,
        fallback_eligible: bool | None = None,
        request_id: str | None = None,
        retry_after: float | None = None,
        provider_code: str | None = None,
        raw_error: Any = None,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.model = model
        self.status_code = status_code
        self.request_id = request_id
        self.retry_after = retry_after
        self.provider_code = provider_code
        self.raw_error = raw_error
        if retryable is not None:
            self.retryable = retryable
        if fallback_eligible is not None:
            self.fallback_eligible = fallback_eligible
        if isinstance(raw_error, BaseException) and self.__cause__ is None:
            self.__cause__ = raw_error

    def to_dict(self) -> dict[str, Any]:
        data = super().to_dict()
        data.update(
            provider=self.provider, model=self.model, status_code=self.status_code,
            request_id=self.request_id, retry_after=self.retry_after, provider_code=self.provider_code,
        )
        return data

    def __str__(self) -> str:
        tag = " ".join(
            part for part in ((self.provider or "").upper(), f"HTTP {self.status_code}" if self.status_code else "")
            if part
        )
        return f"[{tag}] {self.message}" if tag else self.message


class _ProviderKwargs(TypedDict, total=False):
    """Keyword arguments shared by every ProviderError subclass."""

    provider: str
    model: str
    status_code: int | None
    retryable: bool | None
    fallback_eligible: bool | None
    request_id: str | None
    retry_after: float | None
    provider_code: str | None
    raw_error: Any


# =============================================================================
# Upstream providers: access
# =============================================================================


class AuthenticationError(ProviderError):
    """Credentials are missing, invalid or expired (HTTP 401). Not retryable."""

    code = "authentication_failed"
    default_message = "Authentication failed. Check your API key."
    fallback_eligible = True  # this key is unusable; another provider's may work


class CredentialsExpiredError(AuthenticationError):
    """The credentials were valid but have expired (an expired token, a lapsed
    cloud session such as AWS STS). Not retryable as-is: refresh the credentials
    first. An adapter that can refresh may do so and retry once."""

    code = "credentials_expired"
    default_message = "The credentials have expired. Refresh them and try again."


class PermissionDeniedError(AuthenticationError):
    """Credentials are valid but not allowed to do this (HTTP 403): wrong plan,
    region, model access or scope. Not retryable."""

    code = "permission_denied"
    default_message = "The credentials do not have permission for this request."


class RegionNotSupportedError(PermissionDeniedError):
    """The provider doesn't serve your country or region (e.g. OpenAI's
    "country, region, or territory not supported", Gemini's "User location is not
    supported", some free tiers). Not retryable: use another provider, a regional
    endpoint (Azure, Bedrock) or a gateway."""

    code = "region_not_supported"
    default_message = "This provider is not available in your country or region."


class AccountDisabledError(PermissionDeniedError):
    """The provider account or organization is deactivated, suspended or disabled.
    Not retryable: the account owner must resolve it with the provider."""

    code = "account_disabled"
    default_message = "The provider account or organization is disabled."


# =============================================================================
# Upstream providers: invalid requests (never retry, except ConflictError)
# =============================================================================


class InvalidRequestError(ProviderError):
    """The provider rejected the request itself (HTTP 4xx). Not retryable:
    the same request will fail again. Fix the input. (Alias: `BadRequestError`.)"""

    code = "invalid_request"
    default_message = "The request was rejected as invalid."


class InvalidMessageError(InvalidRequestError, ValueError):
    """A message (or message-like input) is malformed or has an unsupported shape.

    Also a ``ValueError``, so ``except ValueError`` around input handling works.

    Raised locally while normalising input, before any network call."""

    code = "invalid_message"
    default_message = "A message is malformed or has an unsupported shape."


class ConversationError(InvalidRequestError, ValueError):
    """The conversation is structurally invalid (also a ``ValueError``): orphaned tool results, unanswered
    tool calls, results arriving out of order. Raised locally, before any network call."""

    code = "invalid_conversation"
    default_message = "The conversation is structurally invalid."


class CapabilityMismatchError(InvalidRequestError):
    """The model doesn't support something the request needs (tools, vision,
    structured output...). Raised locally, before any network call."""

    code = "capability_mismatch"
    fallback_eligible = True  # another model may have the capability

    def __init__(
        self,
        message: str | None = None,
        *,
        capability: str = "",
        **kwargs: Unpack[_ProviderKwargs],
    ) -> None:
        self.capability = capability
        where = "/".join(p for p in (kwargs.get("provider", ""), kwargs.get("model", "")) if p)
        super().__init__(message or f"{where or 'This model'} does not support {capability or 'that capability'}.", **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "capability": self.capability}


class UnsupportedFeatureError(CapabilityMismatchError):
    """The request needs several features the target provider/model lacks.

    Same as `CapabilityMismatchError` (so ``except CapabilityMismatchError``
    catches it) but lists every missing feature: ``features=["tools", "vision"]``.
    """

    code = "unsupported_feature"

    def __init__(
        self,
        message: str | None = None,
        *,
        features: Sequence[str] | str = (),
        **kwargs: Unpack[_ProviderKwargs],
    ) -> None:
        self.features = [features] if isinstance(features, str) else list(features)
        super().__init__(message, capability=", ".join(self.features), **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "features": self.features}


class UnsupportedParameterError(InvalidRequestError):
    """The model rejected a request parameter or value: for example
    ``temperature`` on a reasoning model, or ``max_tokens`` where the provider
    wants ``max_completion_tokens``. Not retryable: drop or rename the parameter."""

    code = "unsupported_parameter"

    def __init__(
        self,
        message: str | None = None,
        *,
        parameter: str = "",
        **kwargs: Unpack[_ProviderKwargs],
    ) -> None:
        self.parameter = parameter
        text = (
            f"The parameter '{parameter}' is not supported by this model."
            if parameter
            else "A request parameter is not supported by this model."
        )
        super().__init__(message or text, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "parameter": self.parameter}


class UnsupportedMediaError(InvalidRequestError):
    """The provider could not accept or read an attached image, audio file or
    document: an unsupported format, a corrupt file, an unreachable image URL.
    Not retryable: convert, re-encode or re-upload the attachment."""

    code = "unsupported_media"
    default_message = "The provider could not accept or read an attached image, audio file or document."

    def __init__(
        self,
        message: str | None = None,
        *,
        media_type: str = "",
        **kwargs: Unpack[_ProviderKwargs],
    ) -> None:
        super().__init__(message, **kwargs)
        self.media_type = media_type

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "media_type": self.media_type}


class NotFoundError(InvalidRequestError):
    """The requested resource doesn't exist (HTTP 404): a wrong endpoint or base URL,
    an expired file id, a deleted assistant..."""

    code = "not_found"
    default_message = "The requested resource was not found."


class ModelNotFoundError(NotFoundError):
    """The model id doesn't exist on that provider or server (HTTP 404): check the
    spelling, your access, or `ollama pull <model>` for local models."""

    code = "model_not_found"
    fallback_eligible = True  # also covers retired models

    def __init__(self, message: str | None = None, **kwargs: Unpack[_ProviderKwargs]) -> None:
        model, provider = kwargs.get("model", ""), kwargs.get("provider", "")
        text = f"Model '{model}' was not found" + (f" on provider '{provider}'" if provider else "") + "."
        super().__init__(message or text, **kwargs)


class ModelDeprecatedError(ModelNotFoundError):
    """The model has been retired or sunset by the provider. A subclass of
    `ModelNotFoundError`, so ``except ModelNotFoundError`` catches it too.
    `replacement` names the suggested successor when the provider gave one."""

    code = "model_deprecated"

    def __init__(
        self,
        message: str | None = None,
        *,
        replacement: str = "",
        **kwargs: Unpack[_ProviderKwargs],
    ) -> None:
        self.replacement = replacement
        model = kwargs.get("model", "")
        text = f"Model '{model}' has been deprecated or retired." if model else "This model has been deprecated or retired."
        if replacement:
            text += f" Use '{replacement}' instead."
        super().__init__(message or text, **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "replacement": self.replacement}


class ConflictError(InvalidRequestError):
    """The request conflicts with the current state of a resource (HTTP 409):
    a lock timeout, a concurrent update, a resource that already exists.

    Retryable by default because the OpenAI and Anthropic SDKs retry 409s (the
    usual cause is a transient lock or concurrent write). An adapter that knows
    the conflict is permanent should pass ``retryable=False``.
    """

    code = "conflict"
    default_message = "The request conflicts with the current state of the resource."
    retryable = True
    fallback_eligible = True


class UnprocessableEntityError(InvalidRequestError):
    """The request is well-formed but semantically invalid (HTTP 422). Not
    retryable: fix the input."""

    code = "unprocessable_entity"
    default_message = "The request could not be processed: it is well-formed but semantically invalid."


class ContextWindowExceededError(InvalidRequestError):
    """Prompt plus requested output exceeds the model's context window.

    Not retryable as-is. Shorten the input, summarise history, or pick a
    longer-context model. `token_count` and `max_tokens` are filled in when the
    provider's message states them.
    """

    code = "context_window_exceeded"
    default_message = "The input exceeds the model's context window."
    fallback_eligible = True  # only to a model with a larger window: the router must check

    def __init__(
        self,
        message: str | None = None,
        *,
        token_count: int | None = None,
        max_tokens: int | None = None,
        **kwargs: Unpack[_ProviderKwargs],
    ) -> None:
        super().__init__(message, **kwargs)
        self.token_count = token_count
        self.max_tokens = max_tokens

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "token_count": self.token_count, "max_tokens": self.max_tokens}


class PayloadTooLargeError(InvalidRequestError):
    """The request *body* is too big (HTTP 413, an oversized image or PDF, a single
    string over the field limit). Different from the context window: shrink or
    compress the attachment, or upload it as a file and reference it."""

    code = "payload_too_large"
    default_message = "The request body is too large. Reduce the size of attachments or text."


class ContentPolicyViolationError(InvalidRequestError):
    """The provider's safety or moderation system blocked the input or output.

    `stage` says which side tripped it ("input" or "output") when known;
    `flagged_categories` lists the categories the provider reported.
    """

    code = "content_policy_violation"
    default_message = "The request was blocked by the provider's content policy."

    def __init__(
        self,
        message: str | None = None,
        *,
        flagged_categories: Sequence[str] = (),
        stage: Literal["input", "output"] | None = None,
        **kwargs: Unpack[_ProviderKwargs],
    ) -> None:
        super().__init__(message, **kwargs)
        self.flagged_categories = list(flagged_categories)
        self.stage = stage

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "flagged_categories": self.flagged_categories, "stage": self.stage}


# =============================================================================
# Upstream providers: capacity and availability
# =============================================================================


class RateLimitError(ProviderError):
    """Too many requests or tokens per minute (HTTP 429). Retryable after a delay.

    `retry_after` (seconds) is the provider's suggested wait, when given.
    """

    code = "rate_limit_exceeded"
    default_message = "Rate limit exceeded."
    retryable = True
    fallback_eligible = True


class QuotaExceededError(ProviderError):
    """Credits, billing or hard quota exhausted. **Not retryable.**

    Deliberately a sibling of `RateLimitError`, not a subclass: providers often
    return HTTP 429 for both, but waiting never fixes an empty balance, and
    retrying would just burn time. Surface it to the account owner.
    """

    code = "quota_exceeded"
    default_message = "Quota or credits exhausted. Check the provider's billing."
    fallback_eligible = True  # another provider has its own balance


class ProviderTimeoutError(ProviderError):
    """The call timed out. Retryable. Covers client-side timeouts, gateway timeouts
    (504) and slow self-hosted inference. `status_code` is normally None."""

    code = "provider_timeout"
    default_message = "The request timed out."
    retryable = True
    fallback_eligible = True


class ProviderConnectionError(ProviderError):
    """Couldn't reach the host: DNS failure, refused connection, proxy error, or a
    local server (Ollama, vLLM) that isn't running. Retryable."""

    code = "provider_connection_failed"
    default_message = "Could not connect to the provider."
    retryable = True
    fallback_eligible = True


class ProviderServerError(ProviderError):
    """The provider failed internally (HTTP 5xx). Retryable."""

    code = "provider_server_error"
    default_message = "The provider had an internal error."
    retryable = True
    fallback_eligible = True


class ServiceUnavailableError(ProviderServerError):
    """The provider is overloaded or temporarily down (HTTP 503, Anthropic 529
    "overloaded", Gemini UNAVAILABLE). Retryable; honour `retry_after`."""

    code = "service_unavailable"
    default_message = "The provider is overloaded or temporarily unavailable. Retry shortly."


class ModelLoadingError(ProviderError):
    """The server is still loading the model into GPU/RAM (cold start). Retryable."""

    code = "model_loading"
    default_message = "The model is still loading. Try again shortly."
    retryable = True
    fallback_eligible = True


class InvalidResponseError(ProviderError):
    """The provider answered, but the reply is malformed or unusable: invalid JSON,
    an HTML error page from a gateway, no choices, an unexpected schema.

    Not retryable by default (it is often a deterministic adapter or server bug);
    an adapter that knows the failure is transient can pass ``retryable=True``.
    """

    code = "invalid_response"
    default_message = "The provider returned a malformed or unexpected response."
    fallback_eligible = True  # evidence this provider is unhealthy; another may answer


class OutputTruncatedError(ProviderError):
    """The model stopped because it hit the output token limit before finishing
    (finish reason ``length`` / ``max_tokens``), and the caller needed a complete
    answer (for example JSON for structured output). Not retryable as-is: raise
    ``max_tokens`` or shorten the task. `partial_text` holds what was produced."""

    code = "output_truncated"
    default_message = "The model stopped at its output token limit before finishing."

    def __init__(
        self,
        message: str | None = None,
        *,
        partial_text: str = "",
        max_tokens: int | None = None,
        **kwargs: Unpack[_ProviderKwargs],
    ) -> None:
        super().__init__(message, **kwargs)
        self.partial_text = partial_text
        self.max_tokens = max_tokens

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "max_tokens": self.max_tokens}


class StreamError(ProviderError):
    """A streaming response failed to start or continue.

    Retryable in principle, but note that once output has been delivered a
    retry would duplicate it: Orqestra's retry middleware only retries a stream
    that failed *before* its first event.
    """

    code = "stream_error"
    default_message = "The response stream failed."
    retryable = True
    fallback_eligible = True  # only before the first event has been delivered


class StreamInterruptedError(StreamError):
    """An in-flight stream dropped mid-generation. `partial_text` holds whatever
    was received, so applications can show or resume it."""

    code = "stream_interrupted"
    default_message = "The response stream was interrupted."

    def __init__(
        self,
        message: str | None = None,
        *,
        partial_text: str = "",
        **kwargs: Unpack[_ProviderKwargs],
    ) -> None:
        super().__init__(message, **kwargs)
        self.partial_text = partial_text


class StreamTimeoutError(StreamInterruptedError):
    """A stream stalled: no event arrived within the idle timeout. A kind of
    interruption, so it carries `partial_text` too."""

    code = "stream_timeout"
    default_message = "The response stream stalled: no data arrived within the idle timeout."

    def __init__(
        self,
        message: str | None = None,
        *,
        idle_seconds: float | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(message, **kwargs)
        self.idle_seconds = idle_seconds

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "idle_seconds": self.idle_seconds}


# =============================================================================
# Embeddings, reranking and vector stores
# =============================================================================


class EmbeddingError(ProviderError):
    """An embedding provider failed to embed the input."""

    code = "embedding_error"
    default_message = "Embedding failed."


class RerankError(ProviderError):
    """A reranking provider failed to rerank the candidates."""

    code = "rerank_error"
    default_message = "Reranking failed."


class VectorStoreError(ProviderError):
    """A vector database operation failed (connect, upsert, query, delete)."""

    code = "vector_store_error"
    default_message = "Vector store operation failed."


class CollectionNotFoundError(VectorStoreError):
    """The collection / index / namespace doesn't exist."""

    code = "collection_not_found"

    def __init__(
        self,
        message: str | None = None,
        *,
        collection: str = "",
        **kwargs: Unpack[_ProviderKwargs],
    ) -> None:
        self.collection = collection
        super().__init__(message or f"Collection '{collection}' was not found.", **kwargs)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "collection": self.collection}


class DimensionMismatchError(VectorStoreError):
    """Vector length doesn't match the collection's dimension: the classic result
    of switching embedding models without re-indexing."""

    code = "dimension_mismatch"

    def __init__(
        self,
        message: str | None = None,
        *,
        expected: int | None = None,
        actual: int | None = None,
        **kwargs: Unpack[_ProviderKwargs],
    ) -> None:
        self.expected = expected
        self.actual = actual
        super().__init__(
            message
            or f"Vector dimension mismatch: collection expects {expected}, got {actual}. "
            "Did the embedding model change? Re-index with the new model.",
            **kwargs,
        )

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "expected": self.expected, "actual": self.actual}


class VectorStoreConnectionError(VectorStoreError):
    """Couldn't reach the vector database (network, DNS, the server is down).
    Retryable."""

    code = "vector_store_connection_failed"
    default_message = "Could not connect to the vector store."
    retryable = True


# =============================================================================
# Structured output and guardrails
# =============================================================================


class StructuredOutputError(OrqestraError):
    """The model's output didn't parse or validate against the requested schema.

    `text` is the raw output and `raw_error` the validation error, so callers can
    log them or re-prompt the model with the failure. `response` is the model's
    whole response when there was one (its usage is already counted).
    """

    code = "structured_output_invalid"
    default_message = "The model output did not match the requested schema."

    def __init__(self, message: str | None = None, *, text: str = "", raw_error: Any = None, response: Any = None) -> None:
        super().__init__(message)
        self.text = text
        self.raw_error = raw_error
        self.response = response


class GuardrailViolationError(OrqestraError):
    """An input or output guardrail blocked the request: PII detected, a banned
    topic, a policy rule. This is *your* guardrail (distinct from the provider's
    `ContentPolicyViolationError`). `guardrail` names the rule, `stage` says
    where it fired ("input", "output", "tool_input" or "tool_output"), and `categories` lists what
    it flagged. Never include the offending content in the message."""

    code = "guardrail_violation"
    default_message = "A guardrail blocked this request."

    def __init__(
        self,
        message: str | None = None,
        *,
        guardrail: str = "",
        stage: Literal["input", "output", "tool_input", "tool_output"] | None = None,
        categories: Sequence[str] = (),
    ) -> None:
        self.guardrail = guardrail
        self.stage = stage
        self.categories = list(categories)
        text = message or (f"Guardrail '{guardrail}' blocked this request." if guardrail else None)
        super().__init__(text)

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "guardrail": self.guardrail,
            "stage": self.stage,
            "categories": self.categories,
        }


class HookError(OrqestraError):
    """A hook failed: it raised an unexpected exception, exceeded its timeout, or
    returned something the hook point does not accept. `hook` names it and
    `point` says where it was registered (``"llm.before"``). A hook that
    *deliberately* blocks raises `GuardrailViolationError` instead, and an
    Orqestra error raised by a hook is passed through unchanged."""

    code = "hook_error"
    default_message = "A hook failed."

    def __init__(self, message: str | None = None, *, hook: str = "", point: str = "", raw_error: Any = None) -> None:
        self.hook = hook
        self.point = point
        self.raw_error = raw_error
        text = message
        if text is None and hook:
            text = f"Hook '{hook}'" + (f" at {point}" if point else "") + " failed."
        super().__init__(text)
        if isinstance(raw_error, BaseException) and self.__cause__ is None:
            self.__cause__ = raw_error

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "hook": self.hook, "point": self.point}


# =============================================================================
# Tools
# =============================================================================


class ToolError(OrqestraError):
    """Base for tool-calling failures. An agent loop should usually catch these
    and feed `to_dict()` back to the model as the tool result so it can recover.

    Two subclasses are the exception: `ToolFatalError` stops the run and
    `ToolOutcomeUnknownError` pauses it for reconciliation. Neither is shown to
    the model, because the model cannot fix them."""
    code = "tool_error"
    default_message = "A tool call failed."

    def __init__(self, message: str | None = None, *, tool_name: str = "", raw_error: Any = None) -> None:
        super().__init__(message)
        self.tool_name = tool_name
        self.raw_error = raw_error
    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "tool_name": self.tool_name}


class ToolNotFoundError(ToolError):
    """The model asked for a tool that isn't registered."""
    code = "tool_not_found"

    def __init__(self, message: str | None = None, *, tool_name: str = "", raw_error: Any = None) -> None:
        super().__init__(message or f"No tool named '{tool_name}' is available.", tool_name=tool_name, raw_error=raw_error)


class ToolArgumentsError(ToolError):
    """The arguments the model produced don't satisfy the tool's schema."""
    code = "tool_arguments_invalid"

    def __init__(self, message: str | None = None, *, tool_name: str = "", raw_error: Any = None) -> None:
        super().__init__(message or f"Invalid arguments for tool '{tool_name}'.", tool_name=tool_name, raw_error=raw_error)


class ToolExecutionError(ToolError):
    """The tool ran and failed: a native function, an HTTP integration or an MCP action.

    Raise it with ``retryable=True`` from a tool when another attempt may succeed; the tool's ``retries`` then apply."""
    code = "tool_execution_failed"

    def __init__(
        self, message: str | None = None, *, tool_name: str = "", retryable: bool | None = None, raw_error: Any = None
    ) -> None:
        super().__init__(message or f"Execution failed for tool '{tool_name}'.", tool_name=tool_name, raw_error=raw_error)
        if retryable is not None:
            self.retryable = retryable


class ToolTimeoutError(ToolError):
    """The tool did not finish within its time limit. Retryable: a slow
    integration may succeed on the next call."""
    code = "tool_timeout"
    retryable = True

    def __init__(
        self,
        message: str | None = None,
        *,
        tool_name: str = "",
        timeout: float | None = None,
        raw_error: Any = None,
    ) -> None:
        self.timeout = timeout
        text = message or (
            f"Tool '{tool_name}' timed out" + (f" after {timeout} seconds." if timeout is not None else ".")
        )
        super().__init__(text, tool_name=tool_name, raw_error=raw_error)
    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "timeout": self.timeout}


class ToolPermissionDeniedError(ToolError):
    """The tool was not allowed to run: a policy blocked it, or a human reviewer
    declined an approval request. Not retryable."""
    code = "tool_permission_denied"

    def __init__(self, message: str | None = None, *, tool_name: str = "", raw_error: Any = None) -> None:
        super().__init__(message or f"Tool '{tool_name}' was not permitted to run.", tool_name=tool_name, raw_error=raw_error)


class ToolFatalError(ToolError):
    """A tool failed in a way that must stop the whole run.

    Every other `ToolError` is fed back to the model so it can recover; this one
    is **re-raised by the agent loop and never shown to the model**. Raise it for
    corrupted state, a safety stop, or a failure after which continuing could do
    harm. Not retryable. (Alias: `Fatal`.)
    """
    code = "tool_fatal"
    default_message = "A tool failed fatally; the run was stopped."


class ToolOutcomeUnknownError(ToolError):
    """A tool with side effects may or may not have acted, and Orqestra cannot tell which.

    This happens when a call times out, a connection drops after the request was
    sent, the server answers 5xx, the tool's own code crashes, or the process dies
    between "the payment request was sent" and "the result was saved". A blind
    retry could charge a customer twice, so Orqestra **never re-runs it
    automatically**. The tool's ``check`` function (``@oq.tool(check=...)``) is
    asked first; this error means there was none, or it could not tell either.

    Resolve it by looking the action up with `idempotency_key`, then record the
    answer in the executor's idempotency store: ``store.complete(key, result)`` if
    it happened, ``store.release(key)`` if it did not. Not retryable and, like
    `ToolFatalError`, never shown to the model.
    """
    code = "tool_outcome_unknown"
    default_message = (
        "The outcome of a tool call is unknown: it started but no result was recorded. "
        "It will not be re-run automatically."
    )

    def __init__(
        self,
        message: str | None = None,
        *,
        tool_name: str = "",
        tool_call_id: str = "",
        run_id: str = "",
        idempotency_key: str = "",
        raw_error: Any = None,
    ) -> None:
        self.tool_call_id = tool_call_id
        self.run_id = run_id
        self.idempotency_key = idempotency_key
        text = message
        if text is None and tool_name:
            text = (
                f"The outcome of tool '{tool_name}' is unknown: it may or may not have acted. "
                "It will not be re-run automatically; look it up"
                + (f" with idempotency key {idempotency_key}" if idempotency_key else "")
                + " and record the answer."
            )
        super().__init__(text, tool_name=tool_name, raw_error=raw_error)

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "tool_call_id": self.tool_call_id,
            "run_id": self.run_id,
            "idempotency_key": self.idempotency_key,
        }


# =============================================================================
# Agents, limits and resilience
# =============================================================================


class AgentError(OrqestraError):
    """Base for failures in the agent loop itself (not in a model or tool)."""
    code = "agent_error"
    default_message = "The agent failed."


class MaxIterationsExceededError(AgentError):
    """The agent hit its step limit without finishing. Usually a looping model or an
    under-specified task. `max_iterations` is the limit that was hit."""
    code = "max_iterations_exceeded"

    def __init__(self, message: str | None = None, *, max_iterations: int | None = None) -> None:
        self.max_iterations = max_iterations
        super().__init__(message or f"Agent stopped after reaching its limit of {max_iterations} iterations.")

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "max_iterations": self.max_iterations}


class LoopDetectedError(AgentError):
    """The model kept asking for the same tool call and kept getting the same result.

    `tool_names` are the repeated calls and `repeats` is how many rounds in a row gave
    that result. Usually the tool's result does not tell the model what to do next."""
    code = "loop_detected"

    def __init__(self, message: str | None = None, *, tool_names: Sequence[str] = (), repeats: int | None = None) -> None:
        self.tool_names = list(tool_names)
        self.repeats = repeats
        names = ", ".join(self.tool_names) or "the same tool"
        super().__init__(message or f"The model asked again for {names} after {repeats} rounds in a row with the same calls and results.")

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "tool_names": self.tool_names, "repeats": self.repeats}


class AgentNotFoundError(AgentError):
    """No agent is defined under that name."""
    code = "agent_not_found"

    def __init__(self, message: str | None = None, *, name: str = "", available: Sequence[str] = ()) -> None:
        self.name = name
        self.available = sorted(available)
        text = f"No agent named '{name}' is defined."
        if self.available:
            text += f" Defined: {', '.join(self.available)}."
        super().__init__(message or text)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "name": self.name, "available": self.available}


class AgentTimeoutError(AgentError):
    """The agent run exceeded its overall time limit. `timeout` is the limit in
    seconds."""
    code = "agent_timeout"

    def __init__(self, message: str | None = None, *, timeout: float | None = None) -> None:
        self.timeout = timeout
        super().__init__(
            message or ("Agent run timed out" + (f" after {timeout} seconds." if timeout is not None else "."))
        )

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "timeout": self.timeout}


class HandoffError(AgentError):
    """A run of agents handing work to each other was stopped: more handoffs than ``max_handoffs``, or one agent
    entered more often than ``max_visits`` (A to B to A to B ...). ``path`` lists the agents in the order they ran."""
    code = "handoff_error"

    def __init__(self, message: str | None = None, *, path: Sequence[str] = (), limit: str = "") -> None:
        self.path = list(path)
        self.limit = limit
        super().__init__(message or f"The agents handed work to each other too often ({' -> '.join(self.path)}).")

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "path": self.path, "limit": self.limit}


class FeatureNotBuiltError(ConfigurationError):
    """An argument was given for a feature that is planned but not built yet. It is refused, never silently ignored.
    ``feature`` names the argument and ``stage`` the roadmap stage that builds it."""
    code = "feature_not_built"

    def __init__(self, message: str | None = None, *, feature: str = "", stage: str = "") -> None:
        self.feature = feature
        self.stage = stage
        super().__init__(message or f"'{feature}' is not built yet (planned for {stage}). Remove it for now.")

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "feature": self.feature, "stage": self.stage}


class BudgetExceededError(OrqestraError):
    """A spending or token budget *you* configured was exceeded (distinct from the
    provider's `QuotaExceededError`). Used for per-tenant / per-run cost caps."""
    code = "budget_exceeded"

    def __init__(
        self,
        message: str | None = None,
        *,
        budget: str = "cost_usd",
        limit: float | None = None,
        used: float | None = None,
    ) -> None:
        self.budget = budget
        self.limit = limit
        self.used = used
        super().__init__(message or f"Budget '{budget}' exceeded: used {used} of {limit}.")

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "budget": self.budget, "limit": self.limit, "used": self.used}


class RetryExhaustedError(OrqestraError):
    """Every retry attempt failed. `attempts` is how many calls were made and
    `last_error` is the final failure (also set as ``__cause__``). Not retryable:
    the retry budget is spent."""
    code = "retry_exhausted"

    def __init__(
        self,
        message: str | None = None,
        *,
        attempts: int | None = None,
        last_error: BaseException | None = None,
    ) -> None:
        self.attempts = attempts
        self.last_error = last_error
        text = message or (
            f"All {attempts} attempts failed." if attempts is not None else "All retry attempts failed."
        )
        if last_error is not None and not message:
            text += f" Last error: {last_error}"
        super().__init__(text)
        if last_error is not None:
            self.__cause__ = last_error

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "attempts": self.attempts, "last_error": _error_summary(self.last_error)}


class FallbackExhaustedError(OrqestraError):
    """The primary model and every configured fallback failed. `attempted` lists
    the ``provider:model`` references tried, in order, and `errors` holds each
    failure in the same order. Not retryable."""
    code = "fallback_exhausted"
    default_message = "The primary model and all fallback models failed."

    def __init__(
        self,
        message: str | None = None,
        *,
        attempted: Sequence[str] = (),
        errors: Sequence[BaseException] = (),
    ) -> None:
        self.attempted = list(attempted)
        self.errors = list(errors)
        text = message
        if text is None and self.attempted:
            text = f"All models failed: {', '.join(self.attempted)}."
        super().__init__(text)
        if self.errors:
            self.__cause__ = self.errors[-1]

    def to_dict(self) -> dict[str, Any]:
        return {
            **super().to_dict(),
            "attempted": self.attempted,
            "errors": [_error_summary(error) for error in self.errors],
        }


class RoutingError(OrqestraError):
    """The router could not select a provider for the request: none are enabled,
    none support the needed capabilities, or all are excluded. `strategy` is the
    routing strategy in use."""
    code = "routing_failed"
    default_message = "No provider could be selected to handle the request."

    def __init__(self, message: str | None = None, *, strategy: str = "") -> None:
        self.strategy = strategy
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "strategy": self.strategy}


class CircuitBreakerOpenError(OrqestraError):
    """The circuit breaker for a provider is open after repeated failures, so the
    call was refused without being sent. Retryable once the breaker closes; honour
    `retry_after` (seconds)."""
    code = "circuit_breaker_open"
    default_message = "The circuit breaker is open: calls to this provider are temporarily paused."
    retryable = True
    fallback_eligible = True  # skip this provider and try the next

    def __init__(
        self,
        message: str | None = None,
        *,
        provider: str = "",
        retry_after: float | None = None,
    ) -> None:
        self.provider = provider
        self.retry_after = retry_after
        super().__init__(message)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "provider": self.provider, "retry_after": self.retry_after}


class OperationCancelledError(OrqestraError):
    """The operation was cancelled by the caller (a stopped stream, an aborted
    agent run, a closed connection). Not an error in the work itself: don't retry.

    Note ``asyncio.CancelledError`` is a ``BaseException`` and must still be
    re-raised as-is; use this for cooperative, SDK-level cancellation."""
    code = "operation_cancelled"
    default_message = "The operation was cancelled."


# =============================================================================
# Flows
# =============================================================================


class FlowError(OrqestraError):
    """Base for failures in a flow (a deterministic graph of steps). `flow` names
    the flow and `step` the step involved, when known."""
    code = "flow_error"
    default_message = "The flow failed."

    def __init__(self, message: str | None = None, *, flow: str = "", step: str = "", raw_error: Any = None) -> None:
        super().__init__(message)
        self.flow = flow
        self.step = step
        self.raw_error = raw_error
        if isinstance(raw_error, BaseException) and self.__cause__ is None:
            self.__cause__ = raw_error

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "flow": self.flow, "step": self.step}


class FlowValidationError(FlowError):
    """The flow definition is invalid, found when it is *built*, before anything
    runs: a dependency cycle, a step that depends on a missing step, an
    unreachable step. `problems` lists every one found, not just the first."""
    code = "flow_invalid"
    default_message = "The flow definition is invalid."

    def __init__(
        self,
        message: str | None = None,
        *,
        flow: str = "",
        problems: Sequence[str] = (),
        raw_error: Any = None,
    ) -> None:
        self.problems = list(problems)
        text = message
        if text is None and self.problems:
            text = "The flow definition is invalid: " + "; ".join(self.problems) + "."
        super().__init__(text, flow=flow, raw_error=raw_error)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "problems": self.problems}


class FlowStepError(FlowError):
    """A step failed and its failure policy was to stop the flow. The step's own
    exception is `raw_error` (and ``__cause__``); `attempts` is how many times it
    was tried."""
    code = "flow_step_failed"
    default_message = "A flow step failed."

    def __init__(
        self,
        message: str | None = None,
        *,
        flow: str = "",
        step: str = "",
        attempts: int | None = None,
        raw_error: Any = None,
    ) -> None:
        self.attempts = attempts
        text = message
        if text is None and step:
            text = f"Step '{step}'" + (f" of flow '{flow}'" if flow else "") + " failed."
        super().__init__(text, flow=flow, step=step, raw_error=raw_error)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "attempts": self.attempts}


class CompensationError(FlowError):
    """A rollback (compensation) step failed while undoing a failed flow.

    This is the dangerous case: some effects were undone and some were not, for
    example a charge that was refunded but a pickup that was not cancelled.
    `completed` lists the steps already rolled back and `pending` the ones that
    still need manual attention. Never swallow this error."""
    code = "compensation_failed"
    default_message = "A rollback step failed; some effects of the flow were not undone."

    def __init__(
        self,
        message: str | None = None,
        *,
        flow: str = "",
        step: str = "",
        completed: Sequence[str] = (),
        pending: Sequence[str] = (),
        raw_error: Any = None,
    ) -> None:
        self.completed = list(completed)
        self.pending = list(pending)
        text = message
        if text is None and step:
            text = f"Rollback failed at step '{step}'."
            if self.pending:
                text += f" Not yet rolled back: {', '.join(self.pending)}. These need manual attention."
        super().__init__(text, flow=flow, step=step, raw_error=raw_error)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "completed": self.completed, "pending": self.pending}


# =============================================================================
# Durable runs and approvals
# =============================================================================


class RunError(OrqestraError):
    """Base for failures managing durable runs (the journal, resume, approvals).
    `run_id` is the run involved, when known."""
    code = "run_error"
    default_message = "A run operation failed."

    def __init__(self, message: str | None = None, *, run_id: str = "") -> None:
        super().__init__(message)
        self.run_id = run_id

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "run_id": self.run_id}


class RunNotFoundError(RunError):
    """No run exists with that id (nothing to resume, replay or approve)."""
    code = "run_not_found"

    def __init__(self, message: str | None = None, *, run_id: str = "") -> None:
        super().__init__(
            message or (f"No run with id '{run_id}' was found." if run_id else "No run with that id was found."),
            run_id=run_id,
        )


class RunStateError(RunError):
    """The run is in the wrong state for the operation: resuming a run that already
    completed, approving a run that is not waiting. `status` is its current state
    and `expected` lists the states that would have worked."""
    code = "run_state_invalid"

    def __init__(
        self,
        message: str | None = None,
        *,
        run_id: str = "",
        status: str = "",
        expected: Sequence[str] = (),
    ) -> None:
        self.status = status
        self.expected = list(expected)
        text = message
        if text is None and status:
            text = f"Run '{run_id}' is '{status}'" if run_id else f"The run is '{status}'"
            text += f", but this needs it to be {' or '.join(repr(s) for s in self.expected)}." if self.expected else "."
        super().__init__(text, run_id=run_id)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "status": self.status, "expected": self.expected}


class ApprovalError(RunError):
    """Base for failures around human approvals. `approval_id` identifies the request."""
    code = "approval_error"
    default_message = "An approval operation failed."

    def __init__(self, message: str | None = None, *, run_id: str = "", approval_id: str = "") -> None:
        super().__init__(message, run_id=run_id)
        self.approval_id = approval_id

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "approval_id": self.approval_id}


class ApprovalNotFoundError(ApprovalError):
    """No approval request exists with that id."""
    code = "approval_not_found"

    def __init__(self, message: str | None = None, *, run_id: str = "", approval_id: str = "") -> None:
        super().__init__(
            message or (
                f"No approval request with id '{approval_id}' was found."
                if approval_id else "No approval request with that id was found."
            ),
            run_id=run_id,
            approval_id=approval_id,
        )


class ApprovalDeferred(ApprovalError):
    """Raised by an approval handler to say "not now": the run pauses, is saved, and continues with
    ``agent.resume(run_id, approvals=...)`` once someone decides. Needs an agent with a ``checkpointer``."""

    code = "approval_deferred"
    default_message = "The approval was deferred: the run pauses until someone decides."


class ApprovalExpiredError(ApprovalError):
    """The approval request timed out before anyone decided and was auto-rejected.
    `expired_at` is an ISO-8601 timestamp when known. Start a new run (or ask the
    agent again) to request a fresh approval."""
    code = "approval_expired"

    def __init__(
        self,
        message: str | None = None,
        *,
        run_id: str = "",
        approval_id: str = "",
        expired_at: str | None = None,
    ) -> None:
        self.expired_at = expired_at
        text = message
        if text is None and approval_id:
            text = f"Approval request '{approval_id}' expired before it was decided."
        super().__init__(text, run_id=run_id, approval_id=approval_id)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "expired_at": self.expired_at}


# =============================================================================
# Storage, serialization and telemetry export
# =============================================================================


class StorageError(OrqestraError):
    """A local or remote store failed: the run journal, conversation memory, the
    trace database. `backend` names it ("sqlite", "postgres", "redis"...) and
    `operation` what was being done ("append", "load"...). The underlying driver
    exception is `raw_error`."""
    code = "storage_error"
    default_message = "A storage operation failed."

    def __init__(
        self,
        message: str | None = None,
        *,
        backend: str = "",
        operation: str = "",
        raw_error: Any = None,
    ) -> None:
        super().__init__(message)
        self.backend = backend
        self.operation = operation
        self.raw_error = raw_error
        if isinstance(raw_error, BaseException) and self.__cause__ is None:
            self.__cause__ = raw_error

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "backend": self.backend, "operation": self.operation}


class StorageConnectionError(StorageError):
    """Couldn't reach the store (the database is down, a locked SQLite file, a
    dropped connection). Retryable."""
    code = "storage_connection_failed"
    default_message = "Could not connect to the storage backend."
    retryable = True


class SessionConflictError(StorageError):
    """A conversation was changed by someone else after it was read.

    Two requests on one session (a customer who sends two WhatsApp messages at
    once) must not both append to the version they read, or one reply is lost or
    the history is interleaved. The store refuses the second write instead: read
    the session again and retry the turn. `expected` is the version the writer
    read and `actual` the version the store holds.
    """
    code = "session_conflict"
    default_message = "The session changed since it was read. Load it again and retry."
    retryable = True

    def __init__(
        self,
        message: str | None = None,
        *,
        session_id: str = "",
        expected: int | None = None,
        actual: int | None = None,
        backend: str = "",
    ) -> None:
        self.session_id = session_id
        self.expected = expected
        self.actual = actual
        text = message
        if text is None and session_id:
            text = (
                f"Session '{session_id}' changed since it was read (read version {expected}, now {actual}). "
                "Load it again and retry."
            )
        super().__init__(text, backend=backend, operation="append")

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "session_id": self.session_id, "expected": self.expected, "actual": self.actual}


class SerializationError(OrqestraError):
    """A message, run or trace record could not be converted to or from its stored
    form. `record_type` says what kind of record it was."""
    code = "serialization_error"
    default_message = "A record could not be serialized or deserialized."

    def __init__(self, message: str | None = None, *, record_type: str = "", raw_error: Any = None) -> None:
        super().__init__(message)
        self.record_type = record_type
        self.raw_error = raw_error
        if isinstance(raw_error, BaseException) and self.__cause__ is None:
            self.__cause__ = raw_error

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "record_type": self.record_type}


class SchemaVersionError(SerializationError):
    """A stored record was written by a newer version of Orqestra than this one
    can read. Upgrade Orqestra; do not guess at the data. `found` is the record's
    schema version and `supported` the newest this install understands."""
    code = "schema_version_unsupported"
    default_message = "The record uses a newer schema version than this version of Orqestra supports."

    def __init__(
        self,
        message: str | None = None,
        *,
        record_type: str = "",
        found: int | None = None,
        supported: int | None = None,
        raw_error: Any = None,
    ) -> None:
        self.found = found
        self.supported = supported
        text = message
        if text is None and found is not None and supported is not None:
            text = (
                f"The record has schema version {found}, but this version of Orqestra supports up to "
                f"{supported}. Upgrade Orqestra to read it."
            )
        super().__init__(text, record_type=record_type, raw_error=raw_error)

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "found": self.found, "supported": self.supported}


class ExporterError(OrqestraError):
    """A telemetry exporter (SQLite, console, OTLP, Orqestra Cloud) failed to write
    spans. Retryable: failures are almost always transient (a busy database, a
    dropped connection), and the exporter queue retries with backoff. Telemetry
    must never break the application, so this is logged and counted, not raised
    into user code. A *misconfigured* exporter is a `ConfigurationError` instead."""
    code = "exporter_error"
    default_message = "A telemetry exporter failed."
    retryable = True

    def __init__(self, message: str | None = None, *, exporter: str = "", raw_error: Any = None) -> None:
        super().__init__(message)
        self.exporter = exporter
        self.raw_error = raw_error
        if isinstance(raw_error, BaseException) and self.__cause__ is None:
            self.__cause__ = raw_error

    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "exporter": self.exporter}


# =============================================================================
# Data pipeline: ingestion, indexing, retrieval
# =============================================================================


class IngestionError(OrqestraError):
    """Loading, parsing or chunking a document failed. `source` is the file or URL.

    Subclasses narrow the stage that failed. Each has its own ``message_template``
    used when no message is given and a `source` is known."""
    code = "ingestion_failed"
    default_message = "Failed to ingest the document."
    message_template: ClassVar[str] = "Failed to ingest '{source}'."

    def __init__(self, message: str | None = None, *, source: str = "", raw_error: Any = None) -> None:
        self.source = source
        self.raw_error = raw_error
        text = message or (self.message_template.format(source=source) if source else self.default_message)
        super().__init__(text)
    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "source": self.source}


class ParsingError(IngestionError):
    """A document could not be parsed (corrupt PDF, malformed HTML, OCR failure)."""
    code = "parsing_failed"
    default_message = "Failed to parse the document."
    message_template = "Failed to parse '{source}'."


class EncryptedDocumentError(ParsingError):
    """The document is password-protected or encrypted and no usable password was
    given. Not retryable: supply the password or an unprotected copy."""
    code = "document_encrypted"
    default_message = "The document is encrypted or password-protected."
    message_template = "'{source}' is encrypted or password-protected."


class UnsupportedFileTypeError(IngestionError):
    """The file type is not supported by any available parser. `supported` lists
    the types that are."""
    code = "unsupported_file_type"
    default_message = "This file type is not supported."
    message_template = "File type of '{source}' is not supported."

    def __init__(
        self,
        message: str | None = None,
        *,
        source: str = "",
        media_type: str = "",
        supported: Sequence[str] = (),
        raw_error: Any = None,
    ) -> None:
        self.media_type = media_type
        self.supported = sorted(supported)
        super().__init__(message, source=source, raw_error=raw_error)
    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "media_type": self.media_type, "supported": self.supported}


class DocumentTooLargeError(IngestionError):
    """The document exceeds the configured size or page limit. `size_bytes` is its
    size and `max_bytes` the limit (either may be unknown)."""
    code = "document_too_large"
    default_message = "The document is too large to ingest."
    message_template = "'{source}' is too large to ingest."

    def __init__(
        self,
        message: str | None = None,
        *,
        source: str = "",
        size_bytes: int | None = None,
        max_bytes: int | None = None,
        raw_error: Any = None,
    ) -> None:
        self.size_bytes = size_bytes
        self.max_bytes = max_bytes
        super().__init__(message, source=source, raw_error=raw_error)
    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "size_bytes": self.size_bytes, "max_bytes": self.max_bytes}


class EmptyDocumentError(IngestionError):
    """No text could be extracted: a blank file, or a scan with no OCR available."""
    code = "document_empty"
    default_message = "No text could be extracted from the document."
    message_template = "No text could be extracted from '{source}'."


class ChunkingError(IngestionError):
    """Splitting a document into chunks failed (an invalid size or overlap setting,
    or a splitter that produced no chunks)."""
    code = "chunking_failed"
    default_message = "Failed to split the document into chunks."
    message_template = "Failed to split '{source}' into chunks."


class ExtractionError(IngestionError):
    """Extracting structured fields from a document failed (tables, forms, entities)."""
    code = "extraction_failed"
    default_message = "Failed to extract data from the document."
    message_template = "Failed to extract data from '{source}'."


class ClassificationError(IngestionError):
    """Classifying a document failed (no matching category, or the classifier errored)."""
    code = "classification_failed"
    default_message = "Failed to classify the document."
    message_template = "Failed to classify '{source}'."


class IndexingError(OrqestraError):
    """Building or updating a search index failed. `index` names it."""
    code = "indexing_failed"
    default_message = "Failed to build or update the index."
    def __init__(self, message: str | None = None, *, index: str = "", raw_error: Any = None) -> None:
        self.index = index
        self.raw_error = raw_error
        super().__init__(message or (f"Failed to build or update index '{index}'." if index else None))
    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "index": self.index}


class RetrievalError(OrqestraError):
    """Retrieving context (a vector, keyword or hybrid search) failed. `index`
    names the index. The query text is deliberately not stored on the error."""
    code = "retrieval_failed"
    default_message = "Failed to retrieve context."
    def __init__(self, message: str | None = None, *, index: str = "", raw_error: Any = None) -> None:
        self.index = index
        self.raw_error = raw_error
        super().__init__(message or (f"Failed to retrieve context from index '{index}'." if index else None))
    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "index": self.index}


# =============================================================================
# MCP
# =============================================================================
class MCPError(OrqestraError):
    """Base for Model Context Protocol client failures."""
    code = "mcp_error"
    default_message = "An MCP operation failed."
    def __init__(self, message: str | None = None, *, server: str = "", raw_error: Any = None) -> None:
        super().__init__(message)
        self.server = server
        self.raw_error = raw_error
    def to_dict(self) -> dict[str, Any]:
        return {**super().to_dict(), "server": self.server}


class MCPConnectionError(MCPError):
    """Couldn't connect to, or lost connection with, an MCP server. Retryable."""
    code = "mcp_connection_failed"
    default_message = "Could not connect to the MCP server."
    retryable = True


class MCPTimeoutError(MCPError):
    """An MCP server did not answer in time. Retryable."""
    code = "mcp_timeout"
    default_message = "The MCP server did not respond in time."
    retryable = True


class MCPProtocolError(MCPError):
    """An MCP server sent something that breaks the protocol: invalid JSON-RPC, an
    unsupported protocol version, a malformed tool schema. Not retryable."""
    code = "mcp_protocol_error"
    default_message = "The MCP server violated the protocol."


class MCPAuthenticationError(MCPError):
    """An MCP server rejected the credentials (a missing or expired token, a failed
    OAuth flow). Not retryable until the credentials are fixed."""
    code = "mcp_authentication_failed"
    default_message = "The MCP server rejected the credentials."


class MCPServerNotFoundError(MCPError):
    """No MCP server is configured under that name."""
    code = "mcp_server_not_found"
    def __init__(self, message: str | None = None, *, server: str = "", raw_error: Any = None) -> None:
        super().__init__(message or f"No MCP server named '{server}' is configured.", server=server, raw_error=raw_error)

# =============================================================================
# Aliases: alternative names for the same classes
# =============================================================================

ContextLengthExceededError = ContextWindowExceededError
ContentFilterError = ContentPolicyViolationError
ServerError = ProviderServerError
ProviderAPIError = ProviderError
RequestTooLargeError = PayloadTooLargeError
OverloadedError = ServiceUnavailableError
# Names used by the OpenAI / Anthropic / Together / Groq Python SDKs.
BadRequestError = InvalidRequestError
InternalServerError = ProviderServerError
APIConnectionError = ProviderConnectionError
APITimeoutError = ProviderTimeoutError
APIStatusError = ProviderError
APIError = ProviderError
# Names used by Orqestra's own tool and agent API.
Denied = ToolPermissionDeniedError
Fatal = ToolFatalError
MaxStepsError = MaxIterationsExceededError

# =============================================================================
# Mapping provider failures to errors (for adapters)
# =============================================================================

PROVIDER_ERROR_CODES: dict[str, type[ProviderError]] = {
    # OpenAI and OpenAI-compatible (Azure, Groq, Together, vLLM, ...)
    "invalid_api_key": AuthenticationError,
    "incorrect_api_key": AuthenticationError,
    "invalid_request_error": InvalidRequestError,
    "model_not_found": ModelNotFoundError,
    "model_not_available": ModelNotFoundError,  # Together: listed, but only on a dedicated endpoint
    "deploymentnotfound": ModelNotFoundError,  # Azure
    "rate_limit_exceeded": RateLimitError,
    "insufficient_quota": QuotaExceededError,
    "billing_hard_limit_reached": QuotaExceededError,
    "context_length_exceeded": ContextWindowExceededError,
    "string_above_max_length": PayloadTooLargeError,
    "content_filter": ContentPolicyViolationError,
    "content_policy_violation": ContentPolicyViolationError,
    "invalid_prompt": ContentPolicyViolationError,
    "unsupported_country_region_territory": RegionNotSupportedError,
    "account_deactivated": AccountDisabledError,
    "unsupported_parameter": UnsupportedParameterError,
    "unsupported_value": UnsupportedParameterError,
    "invalid_image_url": UnsupportedMediaError,
    "invalid_image_format": UnsupportedMediaError,
    "image_parse_error": UnsupportedMediaError,
    "server_error": ProviderServerError,
    "service_unavailable": ServiceUnavailableError,
    "model_deprecated": ModelDeprecatedError,
    "model_decommissioned": ModelDeprecatedError,
    "model_retired": ModelDeprecatedError,
    "conflict": ConflictError,
    "unprocessable_entity": UnprocessableEntityError,
    "payload_too_large": PayloadTooLargeError,
    # Anthropic
    "authentication_error": AuthenticationError,
    "permission_error": PermissionDeniedError,
    "not_found_error": NotFoundError,
    "request_too_large": PayloadTooLargeError,
    "rate_limit_error": RateLimitError,
    "billing_error": QuotaExceededError,
    "timeout_error": ProviderTimeoutError,
    "api_error": ProviderServerError,
    "overloaded_error": ServiceUnavailableError,
    # Gemini / Google
    "invalid_argument": InvalidRequestError,
    "failed_precondition": InvalidRequestError,
    "unauthenticated": AuthenticationError,
    "permission_denied": PermissionDeniedError,
    "not_found": NotFoundError,
    "aborted": ConflictError,
    "already_exists": ConflictError,
    "resource_exhausted": RateLimitError,
    "unavailable": ServiceUnavailableError,
    "deadline_exceeded": ProviderTimeoutError,
    "internal": ProviderServerError,
    # Amazon Bedrock (botocore's response["Error"]["Code"], lower-cased)
    "validationexception": InvalidRequestError,
    "accessdeniedexception": PermissionDeniedError,
    "unrecognizedclientexception": AuthenticationError,
    "expiredtokenexception": CredentialsExpiredError,
    "resourcenotfoundexception": NotFoundError,
    "throttlingexception": RateLimitError,
    "servicequotaexceededexception": QuotaExceededError,
    "modeltimeoutexception": ProviderTimeoutError,
    "modelnotreadyexception": ModelLoadingError,
    "serviceunavailableexception": ServiceUnavailableError,
    "modelerrorexception": ProviderServerError,
    "internalserverexception": ProviderServerError,
    "modelstreamerrorexception": StreamError,
}
"""Provider error code -> Orqestra class (keys lower-case). Extend with `register_error_code`."""


def register_error_code(code: str, error_class: type[ProviderError]) -> None:
    """Teach `error_from_response` a provider error code (for custom adapters)."""
    if not (isinstance(error_class, type) and issubclass(error_class, ProviderError)):
        raise TypeError("error_class must be a ProviderError subclass")
    PROVIDER_ERROR_CODES[code.strip().lower()] = error_class


# Narrow on purpose: a bare "quota" appears in plain per-minute rate limits
# (e.g. Gemini RESOURCE_EXHAUSTED), which are retryable. Prefer passing `code`.
_QUOTA_RE = re.compile(
    r"insufficient[_ ]quota|exceeded your current quota|insufficient credit|credit balance|"
    r"out of credits?|billing|payment required",
    re.IGNORECASE,
)
_CONTEXT_RE = re.compile(
    r"context[ _]length|context window|maximum context|too many tokens|prompt is too long|"
    r"input is too long|reduce the length of the messages|exceeds the context",
    re.IGNORECASE,
)
_POLICY_RE = re.compile(r"content[ _]policy|content[ _]filter|safety system|usage policies", re.IGNORECASE)
_REGION_RE = re.compile(
    r"unsupported[_ ]country|country, region, or territory|not available in your (?:country|region)|"
    r"location is not supported",
    re.IGNORECASE,
)
_ACCOUNT_RE = re.compile(
    r"organi[sz]ation has been (?:disabled|deactivated|suspended)|"
    r"account (?:has been |is )?(?:deactivated|disabled|suspended)",
    re.IGNORECASE,
)
_PARAM_RE = re.compile(r"unsupported (?:parameter|value)", re.IGNORECASE)
_PARAM_NAME_RE = re.compile(r"unsupported (?:parameter|value):?\s*'([^']+)'", re.IGNORECASE)
_DEPRECATED_RE = re.compile(
    r"deprecated|decommission|retired|sunset|no longer (?:available|supported)", re.IGNORECASE
)
_EXPIRED_RE = re.compile(r"\bexpired\b", re.IGNORECASE)
_LOADING_RE = re.compile(r"\bloading\b|not ready", re.IGNORECASE)

# "maximum context length is 8192 tokens ... resulted in 9000 tokens" (OpenAI)
# "prompt is too long: 210000 tokens > 200000 maximum" (Anthropic)
_CONTEXT_NUMBERS = (
    re.compile(
        r"maximum context length is (?P<max>[\d,]+) tokens.*?(?:resulted in|requested|have|had) (?P<used>[\d,]+) tokens",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(r"(?P<used>[\d,]+) tokens? > (?P<max>[\d,]+) maximum", re.IGNORECASE),
)

# Codes that only say "the request was bad" or "the server failed". When the HTTP
# status is more specific (a 401, a 404, a 503...) the status wins.
_GENERIC_CLASSES: frozenset[type[ProviderError]] = frozenset(
    {InvalidRequestError, ProviderServerError, ProviderError}
)


def _to_int(text: str) -> int | None:
    try:
        return int(text.replace(",", ""))
    except ValueError:
        return None


def _parse_context_numbers(message: str) -> tuple[int | None, int | None]:
    """Best-effort ``(token_count, max_tokens)`` from a context-overflow message."""
    for pattern in _CONTEXT_NUMBERS:
        match = pattern.search(message)
        if match:
            return _to_int(match.group("used")), _to_int(match.group("max"))
    return None, None


def _class_for_status(status: int, message: str) -> type[ProviderError] | None:
    if status == 401:
        return AuthenticationError
    if status == 402:
        return QuotaExceededError
    if status == 403:
        return PermissionDeniedError
    if status in (404, 410):
        return NotFoundError
    if status in (408, 504):
        return ProviderTimeoutError
    if status == 409:
        return ConflictError
    if status == 413:
        return PayloadTooLargeError
    if status == 422:
        return UnprocessableEntityError
    if status == 429:
        return QuotaExceededError if _QUOTA_RE.search(message) else RateLimitError
    if status in (503, 529):
        return ServiceUnavailableError
    if 400 <= status < 500:
        return InvalidRequestError
    if status >= 500:
        return ProviderServerError
    return None


def _refine(error_class: type[ProviderError], message: str) -> type[ProviderError]:
    """Sharpen a generic class using the wording of the message (best effort)."""
    lowered = message.lower()
    if error_class is InvalidRequestError:
        if _CONTEXT_RE.search(message):
            return ContextWindowExceededError
        if _POLICY_RE.search(message):
            return ContentPolicyViolationError
        if _REGION_RE.search(message):
            return RegionNotSupportedError
        if _ACCOUNT_RE.search(message):
            return AccountDisabledError
        if _PARAM_RE.search(message):
            return UnsupportedParameterError
    elif error_class is PermissionDeniedError:
        if _REGION_RE.search(message):
            return RegionNotSupportedError
        if _ACCOUNT_RE.search(message):
            return AccountDisabledError
    elif error_class is AuthenticationError:
        if _ACCOUNT_RE.search(message):
            return AccountDisabledError
        if _EXPIRED_RE.search(message):
            return CredentialsExpiredError
    elif error_class is NotFoundError and "model" in lowered:
        return ModelDeprecatedError if _DEPRECATED_RE.search(message) else ModelNotFoundError
    elif error_class is ServiceUnavailableError and _LOADING_RE.search(message):
        return ModelLoadingError
    return error_class


def _extra_kwargs(error_class: type[ProviderError], message: str) -> dict[str, Any]:
    """Subclass-specific fields that can be read out of the message."""
    if issubclass(error_class, ContextWindowExceededError):
        used, limit = _parse_context_numbers(message)
        return {"token_count": used, "max_tokens": limit}
    if issubclass(error_class, UnsupportedParameterError):
        match = _PARAM_NAME_RE.search(message)
        return {"parameter": match.group(1)} if match else {}
    return {}


def error_from_response(
    message: str,
    *,
    status_code: int | None = None,
    code: str | None = None,
    provider: str | None = "",
    model: str = "",
    request_id: str | None = None,
    retry_after: float | None = None,
    raw_error: Any = None,
) -> ProviderError:
    """Build the right `ProviderError` subclass from a provider failure.

    Precedence: the provider's own error ``code`` (OpenAI code, Anthropic error
    type, Gemini status, Bedrock exception name) wins, *unless* it is a generic
    code (``invalid_request_error``, ``server_error``, ``api_error``...) and the
    ``status_code`` is more specific, in which case the status wins (so a 401
    tagged ``invalid_request_error`` is still an `AuthenticationError`). Then
    message heuristics refine the generic classes (context overflow, content
    policy, unsupported region, disabled account, unsupported parameter, retired
    model, model loading). The heuristics are best effort: pass ``code``
    whenever the provider supplies one.

    ``code`` is stored on the error as ``provider_code``.
    """
    by_code = PROVIDER_ERROR_CODES.get(code.strip().lower()) if code else None
    by_status = _class_for_status(status_code, message) if status_code is not None else None
    if by_code is None or (by_status is not None and by_code in _GENERIC_CLASSES and by_status is not by_code):
        error_class = by_status
    else:
        error_class = by_code
    error_class = _refine(error_class or ProviderError, message)
    return error_class(
        message,
        provider=provider or "",
        model=model,
        status_code=status_code,
        request_id=request_id,
        retry_after=retry_after,
        provider_code=code,
        raw_error=raw_error,
        **_extra_kwargs(error_class, message),
    )

def error_from_status(
    status_code: int,
    message: str,
    *,
    provider: str = "",
    model: str = "",
    retry_after: float | None = None,
    request_id: str | None = None,
    raw_error: Any = None,
) -> ProviderError:
    """Map an HTTP status (plus message) to an error. See `error_from_response`,
    which this wraps, for when the provider also gave you an error code."""
    return error_from_response(
        message, status_code=status_code, provider=provider, model=model,
        retry_after=retry_after, request_id=request_id, raw_error=raw_error,
    )

# Class names of vendor / HTTP-library exceptions (lower-case) -> Orqestra class.
# Used by ``error_from_exception`` when an exception carries no status or code,
# walking the exception's MRO so subclasses match their parents.
_EXCEPTION_NAME_MAP: dict[str, type[ProviderError]] = {
    # OpenAI / Anthropic / Together / Groq SDKs
    "badrequesterror": InvalidRequestError,
    "authenticationerror": AuthenticationError,
    "permissiondeniederror": PermissionDeniedError,
    "notfounderror": NotFoundError,
    "conflicterror": ConflictError,
    "unprocessableentityerror": UnprocessableEntityError,
    "ratelimiterror": RateLimitError,
    "internalservererror": ProviderServerError,
    "apitimeouterror": ProviderTimeoutError,
    "apiconnectionerror": ProviderConnectionError,
    # builtins
    "timeouterror": ProviderTimeoutError,
    "connectionerror": ProviderConnectionError,
    "jsondecodeerror": InvalidResponseError,
    # httpx / requests / aiohttp / ssl / socket
    "timeoutexception": ProviderTimeoutError,
    "connecttimeout": ProviderTimeoutError,
    "readtimeout": ProviderTimeoutError,
    "writetimeout": ProviderTimeoutError,
    "pooltimeout": ProviderTimeoutError,
    "servertimeouterror": ProviderTimeoutError,
    "connecterror": ProviderConnectionError,
    "networkerror": ProviderConnectionError,
    "remoteprotocolerror": ProviderConnectionError,
    "proxyerror": ProviderConnectionError,
    "clientconnectorerror": ProviderConnectionError,
    "serverdisconnectederror": ProviderConnectionError,
    "sslerror": ProviderConnectionError,
    "gaierror": ProviderConnectionError,
}

_REQUEST_ID_HEADERS = ("x-request-id", "request-id", "x-amzn-requestid", "x-amzn-request-id")


def _boto_response(exc: BaseException) -> Mapping[str, Any]:
    """botocore (Bedrock) keeps everything in a dict: ``exc.response["Error"]`` and
    ``exc.response["ResponseMetadata"]``, unlike the attribute-style HTTP SDKs."""
    response = getattr(exc, "response", None)
    return response if isinstance(response, Mapping) else {}


def _status_of(exc: BaseException) -> int | None:
    """HTTP status carried by an exception, whichever attribute the library uses."""
    for source in (exc, getattr(exc, "response", None)):
        if source is None:
            continue
        for attr in ("status_code", "status", "http_status", "code"):
            value = getattr(source, attr, None)
            if isinstance(value, int) and not isinstance(value, bool) and 100 <= int(value) <= 599:
                return int(value)
    meta = _boto_response(exc).get("ResponseMetadata")
    value = meta.get("HTTPStatusCode") if isinstance(meta, Mapping) else None
    if isinstance(value, int) and not isinstance(value, bool) and 100 <= value <= 599:
        return value
    return None

def _code_of(exc: BaseException) -> str | None:
    """The provider's own error code/type from an exception, if it has one."""
    for attr in ("code", "status"):
        value = getattr(exc, attr, None)
        if isinstance(value, str) and value:
            return value
    detail = _boto_response(exc).get("Error")
    if isinstance(detail, Mapping):
        value = detail.get("Code")
        if isinstance(value, str) and value:
            return value
    body = getattr(exc, "body", None)
    if isinstance(body, Mapping):
        inner = body.get("error")
        source = inner if isinstance(inner, Mapping) else body
        for key in ("code", "type", "status"):
            value = source.get(key)
            if isinstance(value, str) and value and value != "error":
                return value
    return None

def _headers_of(exc: BaseException) -> Mapping[str, str] | None:
    meta = _boto_response(exc).get("ResponseMetadata")
    if isinstance(meta, Mapping) and isinstance(meta.get("HTTPHeaders"), Mapping):
        return meta["HTTPHeaders"]  # type: ignore[no-any-return]
    for source in (getattr(exc, "response", None), exc):
        headers = getattr(source, "headers", None)
        if headers is not None and hasattr(headers, "items"):
            return headers  # type: ignore[no-any-return]
    return None


def error_from_exception(
    exc: BaseException,
    *,
    provider: str = "",
    model: str = "",
) -> OrqestraError:
    """Convert any exception an adapter might catch into an Orqestra error.

    * An ``OrqestraError`` is returned unchanged.
    * An exception with an HTTP status or a provider error code (the OpenAI,
      Anthropic, Gemini, botocore and httpx shapes) goes through `error_from_response`,
      with retry-after and request id read from its response headers.
    * Otherwise the exception's class name (and its parents') is matched against
      the SDK names (``APITimeoutError``, ``APIConnectionError``...), httpx and
      aiohttp names, and the builtin ``TimeoutError`` / ``ConnectionError``.
    * Anything else becomes a plain `ProviderError`.

    The original exception is kept as ``raw_error`` and ``__cause__``.
    """
    if isinstance(exc, OrqestraError):
        return exc
    text = getattr(exc, "message", None)
    if not (isinstance(text, str) and text.strip()):
        text = str(exc).strip() or type(exc).__name__
    status = _status_of(exc)
    code = _code_of(exc)
    headers = _headers_of(exc)
    lowered = {str(key).lower(): value for key, value in headers.items()} if headers else {}
    request_id = getattr(exc, "request_id", None)
    if not isinstance(request_id, str) or not request_id:
        request_id = next((lowered[name] for name in _REQUEST_ID_HEADERS if name in lowered), None)
    retry_after = retry_after_from_headers(lowered)
    if status is not None or code is not None:
        return error_from_response(
            text, status_code=status, code=code, provider=provider, model=model,
            request_id=request_id, retry_after=retry_after, raw_error=exc,
        )
    for klass in type(exc).__mro__:
        error_class = _EXCEPTION_NAME_MAP.get(klass.__name__.lower())
        if error_class is not None:
            return error_class(
                text, provider=provider, model=model, request_id=request_id,
                retry_after=retry_after, raw_error=exc,
            )
    return ProviderError(text, provider=provider, model=model, request_id=request_id, raw_error=exc)


def is_retryable(error: BaseException) -> bool:
    """Whether retrying the same request may succeed.

    Uses ``error.retryable`` for Orqestra errors. For anything else only the
    builtin ``TimeoutError`` and ``ConnectionError`` count as retryable; convert
    other exceptions with `error_from_exception` first for a precise answer.
    """
    if isinstance(error, OrqestraError):
        return error.retryable
    return isinstance(error, (TimeoutError, ConnectionError))


def is_fallback_eligible(error: BaseException) -> bool:
    """Whether trying a *different* model or provider may succeed.

    Uses ``error.fallback_eligible`` for Orqestra errors, and looks through a
    `RetryExhaustedError` to the failure that caused it (so a model whose
    retries ran out on a rate limit is still eligible for fallback). For foreign
    exceptions only the builtin ``TimeoutError`` and ``ConnectionError`` count.

    This is a *necessary* condition, not a sufficient one: the router still has
    to pick a model that can actually help (for example, a larger context
    window after `ContextWindowExceededError`).
    """
    if isinstance(error, RetryExhaustedError) and error.last_error is not None:
        return is_fallback_eligible(error.last_error)
    if isinstance(error, OrqestraError):
        return error.fallback_eligible
    return isinstance(error, (TimeoutError, ConnectionError))


def parse_retry_after(value: str | float | None) -> float | None:
    """Parse a ``Retry-After`` header (seconds or an HTTP date) into seconds.

    Returns ``None`` when the value is missing or unusable. Never negative.
    """
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return max(0.0, float(value))
    text = str(value).strip()
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


def retry_after_from_headers(headers: Mapping[str, str] | None) -> float | None:
    """Seconds to wait according to response headers (case-insensitive).

    Prefers the millisecond-precision ``retry-after-ms`` (OpenAI) over the
    standard ``retry-after``.
    """
    if not headers:
        return None
    lowered = {str(key).lower(): value for key, value in headers.items()}
    millis = lowered.get("retry-after-ms")
    if millis is not None:
        try:
            return max(0.0, float(millis) / 1000.0)
        except (TypeError, ValueError):
            pass
    return parse_retry_after(lowered.get("retry-after"))