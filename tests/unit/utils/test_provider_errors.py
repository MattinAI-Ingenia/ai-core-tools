"""Tests for ProviderError transience classification (service-failure warnings)."""

import pytest

from utils.provider_errors import ProviderError, ProviderErrorKind, classify_provider_error


class _StatusError(Exception):
    """Fake provider exception carrying an HTTP status code (openai/httpx shape)."""

    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


def _direct(kind: ProviderErrorKind, message: str) -> ProviderError:
    return ProviderError(kind=kind, message=message)


def test_quota_429_is_structural():
    """429 credit_balance_exhausted (like the OpenAI no-credits case) is structural."""
    exc = _StatusError(
        "Error code: 429 - {'error': {'message': 'You have no credits remaining.', "
        "'code': 'credit_balance_exhausted'}}",
        429,
    )
    err = classify_provider_error(exc, "test-service")
    assert err.kind == ProviderErrorKind.RATE_LIMIT
    assert err.is_transient is False


def test_generic_429_mentioning_the_plan_is_not_quota():
    """A 429 whose text merely mentions the provider's plan is not quota exhaustion."""
    exc = _StatusError("429 - your current plan allows 100 requests per minute", 429)
    err = classify_provider_error(exc, "test-service")
    assert err.kind == ProviderErrorKind.RATE_LIMIT
    assert err.is_transient is True


def test_rate_limit_429_is_transient():
    """A plain 429 rate limit is transient: retry later fixes it."""
    exc = _StatusError("429 - rate limit reached, try again later", 429)
    err = classify_provider_error(exc, "test-service")
    assert err.kind == ProviderErrorKind.RATE_LIMIT
    assert err.is_transient is True


def test_402_insufficient_credits_is_structural():
    """OpenRouter answers exhausted credits with 402: the service must be flagged, not retried."""
    exc = _StatusError(
        "Provider returned error - 402 Payment Required: "
        "Insufficient credits for this request. Add more credits.",
        402,
    )
    err = classify_provider_error(exc, "test-service")
    assert err.kind == ProviderErrorKind.RATE_LIMIT
    assert err.is_transient is False
    assert err.concerns_service is True


def test_402_plain_is_transient():
    """A 402 without quota wording is still a service-class error but retryable-ish; keep it transient."""
    exc = _StatusError("402 - payment required", 402)
    err = classify_provider_error(exc, "test-service")
    assert err.kind == ProviderErrorKind.RATE_LIMIT
    assert err.is_transient is True


def test_auth_is_structural():
    exc = _StatusError("401 Unauthorized", 401)
    err = classify_provider_error(exc, "test-service")
    assert err.kind == ProviderErrorKind.AUTH
    assert err.is_transient is False


def test_5xx_is_transient():
    exc = _StatusError("500 server error", 500)
    err = classify_provider_error(exc, "test-service")
    assert err.kind == ProviderErrorKind.UNAVAILABLE
    assert err.is_transient is True


def test_direct_error_transience():
    assert _direct(ProviderErrorKind.AUTH, "bad key").is_transient is False
    assert _direct(ProviderErrorKind.RATE_LIMIT, "insufficient_quota").is_transient is False
    assert _direct(ProviderErrorKind.RATE_LIMIT, "too many requests").is_transient is True
    assert _direct(ProviderErrorKind.UNAVAILABLE, "upstream down").is_transient is True
    assert _direct(ProviderErrorKind.RETIRED, "service retired").is_transient is True
    assert _direct(ProviderErrorKind.OTHER, "weird").is_transient is True
