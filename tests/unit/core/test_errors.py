"""Tests for orqestra.core.errors."""

from __future__ import annotations

import copy
import inspect
import json
import pickle

import httpx2
import pytest

from orqestra.core import errors as E


def _all_classes() -> dict[type, list[str]]:
    out: dict[type, list[str]] = {}
    for name in E.__all__:
        obj = getattr(E, name)
        if inspect.isclass(obj) and issubclass(obj, BaseException):
            out.setdefault(obj, []).append(name)
    return out


def _make(cls: type) -> E.OrqestraError:
    try:
        return cls()  # type: ignore[no-any-return]
    except TypeError:
        return cls("x")  # type: ignore[no-any-return]


CLASSES = list(_all_classes())


def test_all_names_resolve():
    assert [n for n in E.__all__ if not hasattr(E, n)] == []


def test_codes_are_unique():
    seen: dict[str, str] = {}
    for cls in CLASSES:
        code = _make(cls).code
        assert code not in seen, f"{cls.__name__} duplicates {seen[code]}"
        seen[code] = cls.__name__


@pytest.mark.parametrize("cls", CLASSES, ids=lambda c: c.__name__)
def test_default_instantiation_roundtrip(cls):
    err = _make(cls)
    assert isinstance(err, E.OrqestraError)
    json.dumps(err.to_dict())
    clone = pickle.loads(pickle.dumps(err))
    assert type(clone) is cls and str(clone) == str(err)
    copy.deepcopy(err)


def test_old_names_say_what_to_use_instead():
    import orqestra.errors as public

    with pytest.raises(AttributeError, match=r"use orqestra\.errors\.ProviderError"):
        public.APIError  # noqa: B018
    with pytest.raises(AttributeError, match=r"use orqestra\.core\.errors\.ToolPermissionDeniedError"):
        E.Denied  # noqa: B018
    with pytest.raises(AttributeError, match="feature that is not built yet"):
        public.ChunkingError  # noqa: B018
    with pytest.raises(AttributeError, match="has no attribute 'Nope'"):
        public.Nope  # noqa: B018


def test_raw_error_never_serialized():
    err = E.error_from_status(500, "boom", raw_error={"secret": "key"})
    assert "secret" not in json.dumps(err.to_dict())
    assert err.raw_error == {"secret": "key"}


@pytest.mark.parametrize(
    "status,cls,retry,fallback",
    [
        (401, E.AuthenticationError, False, True),
        (429, E.RateLimitError, True, True),
        (503, E.ServiceUnavailableError, True, True),
        (400, E.InvalidRequestError, False, False),
    ],
)
def test_status_matrix(status, cls, retry, fallback):
    err = E.error_from_status(status, "msg")
    assert type(err) is cls
    assert E.is_retryable(err) is retry
    assert E.is_fallback_eligible(err) is fallback


def test_bad_request_does_not_fall_back():
    assert E.InvalidRequestError.fallback_eligible is False


def test_status_beats_generic_code():
    err = E.error_from_response("nope", status_code=401, code="invalid_request_error")
    assert isinstance(err, E.AuthenticationError)


def test_retry_exhausted_looks_through():
    last = E.RateLimitError(retry_after=1.0)
    wrapped = E.RetryExhaustedError(attempts=3, last_error=last)
    assert E.is_fallback_eligible(wrapped) is True


def test_botocore_style_exception():
    class ClientError(Exception):
        response = {
            "ResponseMetadata": {"HTTPStatusCode": 429, "HTTPHeaders": {"retry-after": "3"}},
            "Error": {"Code": "ThrottlingException"},
        }

    err = E.error_from_exception(ClientError("throttled"))
    assert isinstance(err, E.RateLimitError)
    assert err.retry_after == 3.0


def test_httpx_exceptions():
    assert isinstance(E.error_from_exception(httpx2.ReadTimeout("t")), E.ProviderTimeoutError)
    assert isinstance(E.error_from_exception(httpx2.ConnectError("t")), E.ProviderConnectionError)


def test_retry_after_from_headers():
    assert E.retry_after_from_headers({"Retry-After": "7"}) == 7.0
    assert E.retry_after_from_headers(None) is None


def test_register_error_code():
    E.register_error_code("my_custom_code", E.QuotaExceededError)
    err = E.error_from_response("x", code="MY_CUSTOM_CODE")
    assert isinstance(err, E.QuotaExceededError)
    E.PROVIDER_ERROR_CODES.pop("my_custom_code")


def test_message_errors_are_value_errors():
    assert issubclass(E.InvalidMessageError, ValueError)
    assert issubclass(E.ConversationError, ValueError)


def test_outcome_unknown_is_tool_error():
    assert issubclass(E.ToolOutcomeUnknownError, E.ToolError)