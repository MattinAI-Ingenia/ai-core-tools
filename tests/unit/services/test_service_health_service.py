from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from models.embedding_service import EmbeddingService
from services import service_health_service
from services.service_health_service import ServiceHealthService
from utils.provider_errors import ProviderError, ProviderErrorKind
from utils.service_failure_errors import ServiceCallFailedError

AUTH = ProviderError(ProviderErrorKind.AUTH, "Embedding service 'small' rejected its credentials.")
OTHER = ProviderError(ProviderErrorKind.OTHER, "Indexing failed (RuntimeError).")


class _StatusError(Exception):
    def __init__(self, message: str, status_code: int):
        super().__init__(message)
        self.status_code = status_code


@pytest.fixture
def session():
    s = MagicMock()
    with patch.object(service_health_service, "SessionLocal", return_value=s):
        yield s


def _update_values(session):
    return session.query.return_value.filter.return_value.update.call_args.args[0]


class TestRecordFailure:
    def test_auth_error_is_stored_on_the_service(self, session):
        ServiceHealthService.record_failure(EmbeddingService, SimpleNamespace(service_id=10), AUTH)

        values = _update_values(session)
        assert values[EmbeddingService.last_error] == AUTH.message
        assert values[EmbeddingService.last_error_at] is not None
        session.commit.assert_called_once()
        session.close.assert_called_once()

    @pytest.mark.parametrize("service, error", [
        (SimpleNamespace(service_id=10), OTHER),  # not fixable on the service
        (None, AUTH),                             # no service to blame
    ])
    def test_nothing_is_written(self, session, service, error):
        ServiceHealthService.record_failure(EmbeddingService, service, error)
        session.query.assert_not_called()

    def test_db_failure_is_swallowed(self, session):
        session.commit.side_effect = RuntimeError("db down")

        ServiceHealthService.record_failure(EmbeddingService, SimpleNamespace(service_id=10), AUTH)

        session.rollback.assert_called_once()
        session.close.assert_called_once()


class TestRecordSuccess:
    def test_recorded_error_is_cleared(self, session):
        ServiceHealthService.record_success(EmbeddingService, SimpleNamespace(service_id=10, last_error="x"))

        values = _update_values(session)
        assert values == {EmbeddingService.last_error: None, EmbeddingService.last_error_at: None}
        session.commit.assert_called_once()

    @pytest.mark.parametrize("service", [None, SimpleNamespace(service_id=10, last_error=None)])
    def test_healthy_service_costs_no_query(self, session, service):
        ServiceHealthService.record_success(EmbeddingService, service)
        session.query.assert_not_called()

    def test_db_failure_is_swallowed(self, session):
        session.commit.side_effect = RuntimeError("db down")

        ServiceHealthService.record_success(EmbeddingService, SimpleNamespace(service_id=10, last_error="x"))

        session.rollback.assert_called_once()
        session.close.assert_called_once()


class TestBuildHealth:
    """The health payload exposed on silo/agent responses (service-failure warnings)."""

    def test_warning_from_first_failing_service(self):
        failing = SimpleNamespace(last_error="key rejected", last_error_at=datetime(2026, 11, 30, 10, 0))
        healthy = SimpleNamespace(last_error=None, last_error_at=None)

        health = ServiceHealthService.build_health(
            ("embedding_service", healthy), ("extract_service", failing),
        )

        assert health == {
            "status": "warning", "source": "extract_service",
            "message": "key rejected", "since": failing.last_error_at,
        }

    def test_silo_error_wins_over_services(self):
        service = SimpleNamespace(last_error="key rejected", last_error_at=datetime(2026, 11, 30))

        health = ServiceHealthService.build_health(
            ("embedding_service", service),
            silo_error="index inconsistent", silo_error_at=datetime(2026, 11, 29),
        )

        assert health["source"] == "silo" and "index inconsistent" in health["message"]
        assert health["since"] == datetime(2026, 11, 29)

    def test_ok_when_all_healthy_or_missing(self):
        assert ServiceHealthService.build_health(
            ("embedding_service", None), ("extract_service", SimpleNamespace(last_error=None, last_error_at=None)),
        ) == {"status": "ok", "source": None, "message": None, "since": None}

    def test_dict_shaped_service_is_accepted(self):
        # The agent list serializer passes the repository's service dict, not an ORM object.
        health = ServiceHealthService.build_health(
            ("ai_service", {"last_error": "quota exhausted", "last_error_at": datetime(2026, 11, 30)}),
        )
        assert health["status"] == "warning" and health["message"] == "quota exhausted"


class TestRecordOrRaiseAgentFailure:
    """App Chat's hidden agent owns no service: the turn's AI service is the real failure."""

    @staticmethod
    def _agent():
        return SimpleNamespace(agent_id=41, app_id=1, ai_service=None)

    def test_override_records_the_turn_service_and_raises_without_target(self, session):
        turn_service = SimpleNamespace(service_id=24, description="gpt-x")
        agent = self._agent()
        recorded = {}
        with patch.object(ServiceHealthService, "record_failure", side_effect=lambda m, s, e: recorded.update(s=s)):
            with pytest.raises(ServiceCallFailedError) as excinfo:
                ServiceHealthService.record_or_raise_agent_failure(
                    agent, _StatusError("401 Unauthorized", 401), ai_service=turn_service,
                )
        assert recorded["s"] is turn_service
        assert excinfo.value.error_code == "AGENT_SERVICE_FAILED"
        # No agent page exists to link to: the repair link must not render.
        assert excinfo.value.target_id is None
        assert excinfo.value.app_id == 1
        assert "gpt-x" in excinfo.value.message

    def test_without_override_the_agent_service_is_recorded_and_targeted(self, session):
        agent_service = SimpleNamespace(service_id=24, description="gpt-x")
        agent = SimpleNamespace(agent_id=41, app_id=1, ai_service=agent_service)
        recorded = {}
        with patch.object(ServiceHealthService, "record_failure", side_effect=lambda m, s, e: recorded.update(s=s)):
            with pytest.raises(ServiceCallFailedError) as excinfo:
                ServiceHealthService.record_or_raise_agent_failure(agent, _StatusError("401 Unauthorized", 401))
        assert recorded["s"] is agent_service
        assert excinfo.value.target_id == 41


class TestRecordTestOutcome:
    """A connection test of a saved service is reflected on it (Ready <-> Failing)."""

    def test_success_clears_the_recorded_failure(self, session):
        ServiceHealthService.record_test_outcome(EmbeddingService, 10)

        assert _update_values(session) == {EmbeddingService.last_error: None, EmbeddingService.last_error_at: None}
        session.commit.assert_called_once()

    def test_provider_rejection_is_recorded_without_echoing_the_exception(self, session):
        ServiceHealthService.record_test_outcome(
            EmbeddingService, 10, _StatusError("401 Unauthorized sk-secret", 401), "Embedding service",
        )

        stored = _update_values(session)[EmbeddingService.last_error]
        assert "rejected its credentials" in stored
        assert "sk-secret" not in stored

    def test_transient_failure_changes_nothing(self, session):
        ServiceHealthService.record_test_outcome(EmbeddingService, 10, TimeoutError("slow"), "Embedding service")
        session.query.assert_not_called()

    def test_unsaved_values_change_nothing(self, session):
        ServiceHealthService.record_test_outcome(EmbeddingService, None)
        ServiceHealthService.record_test_outcome(EmbeddingService, None, _StatusError("401", 401))
        session.query.assert_not_called()


class TestTestedServiceId:
    STORED = SimpleNamespace(provider="OpenAI", description="m", endpoint=None)

    def test_unchanged_config_speaks_for_the_saved_service(self):
        assert ServiceHealthService.tested_service_id(self.STORED, 10, "OpenAI", "m", "") == 10

    @pytest.mark.parametrize("provider, model, endpoint", [
        ("Azure", "m", None), ("OpenAI", "other", None), ("OpenAI", "m", "http://x"),
    ])
    def test_edited_config_does_not(self, provider, model, endpoint):
        assert ServiceHealthService.tested_service_id(self.STORED, 10, provider, model, endpoint) is None

    def test_no_stored_service(self):
        assert ServiceHealthService.tested_service_id(None, 10, "OpenAI", "m", None) is None


class TestOptionFieldsCarryTheFailure:
    """Every selection dropdown learns from option_fields which services are failing."""

    def test_last_error_is_carried(self):
        from services.service_lifecycle_service import ServiceLifecycleService

        bad = SimpleNamespace(end_of_service_at=None, deprecation_notice=None, last_error="quota")
        ok = SimpleNamespace(end_of_service_at=None, deprecation_notice=None)
        assert ServiceLifecycleService.option_fields(bad, 30)["last_error"] == "quota"
        assert ServiceLifecycleService.option_fields(ok, 30)["last_error"] is None


class TestBuildSiloHealth:
    @staticmethod
    def _silo(**kw):
        ok = SimpleNamespace(last_error=None, last_error_at=None)
        base = dict(embedding_service=ok, extract_service=ok, keywords_service=ok, last_error=None, last_error_at=None)
        return SimpleNamespace(**{**base, **kw})

    def test_failing_extract_service_is_named(self):
        bad = SimpleNamespace(last_error="quota", last_error_at=None)
        health = ServiceHealthService.build_silo_health(self._silo(extract_service=bad))
        assert (health["status"], health["source"]) == ("warning", "extract_service")

    def test_own_index_error_wins(self):
        bad = SimpleNamespace(last_error="quota", last_error_at=None)
        health = ServiceHealthService.build_silo_health(self._silo(embedding_service=bad, last_error="inconsistent"))
        assert health["source"] == "silo"

    def test_healthy_and_missing_silo(self):
        assert ServiceHealthService.build_silo_health(self._silo())["status"] == "ok"
        assert ServiceHealthService.build_silo_health(None)["status"] == "ok"
