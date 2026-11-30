"""Silo responses expose the health of their services and their own index (service-failure warnings)."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from schemas.silo_schemas import SiloListItemSchema
from services.silo_service import SiloService

NOW = datetime(2026, 11, 30, 10, 0)


def _silo(silo_id=66, last_error=None, last_error_at=None, embedding_service_id=2,
          extract_service_id=19, keywords_service_id=3):
    silo = MagicMock()
    silo.silo_id = silo_id
    silo.name = "Docs"
    silo.description = None
    silo.silo_type = "REPO"
    silo.create_date = NOW
    silo.vector_db_type = "LIGHTRAG"
    silo.last_error = last_error
    silo.last_error_at = last_error_at
    silo.embedding_service_id = embedding_service_id
    silo.extract_service_id = extract_service_id
    silo.keywords_service_id = keywords_service_id
    return silo


def _service(service_id, last_error=None, last_error_at=None):
    s = MagicMock()
    s.service_id = service_id
    s.last_error = last_error
    s.last_error_at = last_error_at
    return s


def _query_sweep(db, results):
    """Map each query(model) call to a result list by model class (service iterates the Query)."""
    def side_effect(model):
        q = MagicMock()
        rows = results[model.__name__]
        q.filter.return_value.all.return_value = rows
        q.filter.return_value.__iter__.return_value = iter(rows)
        return q
    db.query.side_effect = side_effect


def _run(silos, embeddings=(), ai_services=()):
    db = MagicMock()
    _query_sweep(db, {"EmbeddingService": list(embeddings), "AIService": list(ai_services)})
    with patch.object(SiloService, "get_silos_by_app_id", return_value=list(silos)), \
            patch.object(SiloService, "count_docs_in_silo", return_value=3), \
            patch("services.silo_service.ServiceLifecycleService") as lifecycle:
        lifecycle.build_context.return_value = MagicMock()
        lifecycle.warnings_for_silo.return_value = []
        return SiloService.get_silos_list(1, db)


class TestSiloListHealth:
    def test_warning_from_a_failing_embedding_service(self):
        result = _run(
            [_silo()],
            embeddings=[_service(2, last_error="key rejected", last_error_at=NOW)],
        )
        assert result[0].health.model_dump() == {
            "status": "warning", "source": "embedding_service",
            "message": "key rejected", "since": NOW,
        }

    def test_warning_from_a_failing_extract_service(self):
        result = _run(
            [_silo()],
            ai_services=[_service(19, last_error="quota exhausted", last_error_at=NOW)],
        )
        assert result[0].health.source == "extract_service"

    def test_silo_index_error_wins_over_service_errors(self):
        result = _run(
            [_silo(last_error="index inconsistent", last_error_at=NOW)],
            embeddings=[_service(2, last_error="key rejected", last_error_at=NOW)],
        )
        assert result[0].health.source == "silo"

    def test_healthy_silo_is_ok(self):
        result = _run([_silo()], embeddings=[_service(2)], ai_services=[_service(19), _service(3)])
        assert result[0].health.model_dump() == {"status": "ok", "source": None, "message": None, "since": None}

    def test_services_are_fetched_in_two_round_trips_not_per_silo(self):
        """N+1 guard: all service ids are collected before one query per role."""
        db = MagicMock()
        seen = []
        def side_effect(model):
            q = MagicMock()
            q.filter.return_value.all.return_value = []
            seen.append(model)
            return q
        db.query.side_effect = side_effect
        with patch.object(SiloService, "get_silos_by_app_id", return_value=[_silo(i) for i in (1, 2, 3)]), \
                patch.object(SiloService, "count_docs_in_silo", return_value=0), \
                patch("services.silo_service.ServiceLifecycleService") as lifecycle:
            lifecycle.build_context.return_value = MagicMock()
            lifecycle.warnings_for_silo.return_value = []
            SiloService.get_silos_list(1, db)
        assert len(seen) == 2  # EmbeddingService + AIService, once each for the whole list
