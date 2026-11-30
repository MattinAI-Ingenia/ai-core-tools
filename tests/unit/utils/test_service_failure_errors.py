"""Tests for the typed service-failure errors (service-failure warnings)."""

from types import SimpleNamespace

import pytest

from utils.provider_errors import ProviderError, ProviderErrorKind
from utils.service_failure_errors import (
    ServiceCallFailedError,
    agent_service_failure,
    silo_index_inconsistent,
    silo_service_failure,
)


def _quota_error() -> ProviderError:
    return ProviderError(
        kind=ProviderErrorKind.RATE_LIMIT,
        message="AI service 'glm-5-3-flash' has run out of credits or quota. Check the provider account.",
        transient=False,
    )


def _agent():
    return SimpleNamespace(
        agent_id=41, app_id=1, name="experto-fr",
        ai_service=SimpleNamespace(service_id=24, name="glm", description="glm-5-3-flash"),
    )


def test_agent_service_failure_factory():
    err = agent_service_failure(_agent(), _quota_error())
    assert isinstance(err, ServiceCallFailedError)
    assert err.error_code == "AGENT_SERVICE_FAILED"
    assert err.service_name == "glm-5-3-flash"
    assert err.target_id == 41
    assert err.app_id == 1
    assert "glm-5-3-flash" in err.message


def test_silo_service_failure_factory():
    err = silo_service_failure(66, _quota_error(), service_name="gpt-6-luna")
    assert err.error_code == "SILO_SERVICE_FAILED"
    assert err.service_name == "gpt-6-luna"
    assert err.target_id == 66
    assert "66" in err.message


def test_silo_index_inconsistent_factory():
    err = silo_index_inconsistent(66, "vectors missing", app_id=7)
    assert err.error_code == "SILO_INDEX_INCONSISTENT"
    assert err.target_id == 66
    assert err.app_id == 7
    assert "66" in err.message


def test_to_dict_payload_reaches_stream():
    err = agent_service_failure(_agent(), _quota_error())
    payload = err.to_dict()
    assert payload["code"] == "AGENT_SERVICE_FAILED"
    assert payload["service_name"] == "glm-5-3-flash"
    assert payload["target_id"] == 41
    assert payload["app_id"] == 1
    assert payload["message"]


def test_agent_service_failure_without_service():
    agent = _agent()
    agent.ai_service = None
    err = agent_service_failure(agent, _quota_error())
    assert err.service_name is None
