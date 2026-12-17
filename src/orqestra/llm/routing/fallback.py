# src/orqestra/llm/routing/fallback.py
"""When a model has failed for good, may the next one be tried?

A model "fails for good" when its own retries are spent (or its error is not retryable). Whether the
request then moves to the next model is the error's own call (``error.fallback_eligible``) under
``fallback.on: auto``, or the list of error kinds you gave.

Never answered by another model, whatever the settings: a cancelled run, an expired deadline and an
exhausted budget. Those end the run, not the model.

``RetryExhaustedError`` wraps the real failure; the decision is made on the error inside it.
"""

from __future__ import annotations

from collections.abc import Sequence

from orqestra.core.errors import FallbackExhaustedError, RetryExhaustedError
from orqestra.core.events import ErrorInfo, LLMFallbackTriggered
from orqestra.core.settings import FallbackSettings
from orqestra.llm.retry import NEVER_RETRIED

__all__ = ["FallbackState", "root_error", "should_fall_back"]


def root_error(error: BaseException) -> BaseException:
    """The error that really happened: unwraps ``RetryExhaustedError`` to its last failure."""
    seen = 0

    while (
        isinstance(error, RetryExhaustedError)
        and error.last_error is not None
        and seen < 8
    ):
        error = error.last_error
        seen += 1

    return error


def should_fall_back(policy: FallbackSettings, error: BaseException) -> bool:
    """True if ``error`` allows moving to the next model under ``policy``."""
    cause = root_error(error)

    if isinstance(cause, NEVER_RETRIED):
        return False

    return policy.should_fallback(cause)


class FallbackState:
    """What has been tried so far in one request, for the final error and the events."""

    def __init__(self) -> None:
        self.labels: list[str] = []
        self.errors: list[BaseException] = []

    def failed(self, label: str, error: BaseException) -> None:
        """Note that ``label`` (``provider:model``) was tried and failed with ``error``."""
        self.labels.append(label)
        self.errors.append(error)

    @property
    def tried(self) -> int:
        return len(self.labels)

    def event(self, request_id: str, to_label: str) -> LLMFallbackTriggered:
        """The event for moving on from the last failed model to ``to_label``."""
        return LLMFallbackTriggered(
            request_id=request_id,
            from_target=self.labels[-1],
            to_target=to_label,
            error=ErrorInfo.from_exception(self.errors[-1]),
        )

    def exhausted(self) -> FallbackExhaustedError:
        """Every model in the chain failed."""
        return FallbackExhaustedError(attempted=self.labels, errors=self.errors)


def describe_skips(skipped: Sequence[tuple[str, str]]) -> str:
    """``a: reason; b: reason`` for error messages."""
    return "; ".join(f"{name}: {reason}" for name, reason in skipped)
