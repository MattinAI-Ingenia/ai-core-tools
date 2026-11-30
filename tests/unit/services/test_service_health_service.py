from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from models.embedding_service import EmbeddingService
from services import service_health_service
from services.service_health_service import ServiceHealthService
from utils.provider_errors import ProviderError, ProviderErrorKind

AUTH = ProviderError(ProviderErrorKind.AUTH, "Embedding service 'small' rejected its credentials.")
OTHER = ProviderError(ProviderErrorKind.OTHER, "Indexing failed (RuntimeError).")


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
