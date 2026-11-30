"""Repository list responses expose the health of their silo's services (service-failure warnings)."""

from datetime import datetime
from unittest.mock import MagicMock, patch

import pytest

from schemas.repository_schemas import RepositoryListItemSchema
from services.repository_service import RepositoryService

NOW = datetime(2026, 11, 30, 10, 0)


def _silo(last_error=None, last_error_at=None, embedding_service_id=2, extract_service_id=19, keywords_service_id=3):
    silo = MagicMock()
    silo.silo_id = 66
    silo.vector_db_type = "LIGHTRAG"
    silo.last_error = last_error
    silo.last_error_at = last_error_at
    silo.embedding_service_id = embedding_service_id
    silo.extract_service_id = extract_service_id
    silo.keywords_service_id = keywords_service_id
    return silo


def _repo(repository_id=5, silo=None):
    repo = MagicMock()
    repo.repository_id = repository_id
    repo.name = "Docs"
    repo.type = "REPO"
    repo.status = "ready"
    repo.create_date = NOW
    repo.silo = silo
    return repo


def _service(service_id, last_error=None, last_error_at=None):
    s = MagicMock()
    s.service_id = service_id
    s.last_error = last_error
    s.last_error_at = last_error_at
    return s


def _query_sweep(db, results):
    def side_effect(model):
        q = MagicMock()
        rows = results[model.__name__]
        q.filter.return_value.all.return_value = rows
        q.filter.return_value.__iter__.return_value = iter(rows)
        return q
    db.query.side_effect = side_effect


def _run(repos, embeddings=(), ai_services=()):
    db = MagicMock()
    _query_sweep(db, {"EmbeddingService": list(embeddings), "AIService": list(ai_services)})
    with patch("services.repository_service.RepositoryRepository.get_by_app_id", return_value=list(repos)), \
            patch("services.repository_service.ResourceRepository.count_by_repository_id", MagicMock(return_value=3)), \
            patch("services.repository_service.ServiceLifecycleService") as lifecycle:
        lifecycle.build_context.return_value = MagicMock()
        lifecycle.warnings_for_silo.return_value = []
        return RepositoryService.get_repositories_list(1, db)


class TestRepositoryListSiloHealth:
    def test_warning_from_the_silo_index(self):
        result = _run([_repo(silo=_silo(last_error="Vector rebuild failed", last_error_at=NOW))])
        assert result[0].silo_health.model_dump() == {
            "status": "warning", "source": "silo", "message": "Vector rebuild failed", "since": NOW,
        }

    def test_warning_from_a_failing_embedding_service(self):
        result = _run(
            [_repo(silo=_silo())],
            embeddings=[_service(2, last_error="key rejected", last_error_at=NOW)],
        )
        assert result[0].silo_health.source == "embedding_service"

    def test_ok_when_the_silo_is_healthy(self):
        result = _run([_repo(silo=_silo())], embeddings=[_service(2)], ai_services=[_service(19), _service(3)])
        assert result[0].silo_health.status == "ok"

    def test_repo_without_a_silo_is_ok(self):
        result = _run([_repo(silo=None)])
        assert result[0].silo_health.status == "ok"

    def test_the_service_lookups_are_batched_per_role(self):
        """One query per service role for the whole list, never per repository (N+1 guard)."""
        db = MagicMock()
        _query_sweep(db, {"EmbeddingService": [], "AIService": []})
        repos = [_repo(repository_id=i, silo=_silo()) for i in range(4)]
        with patch("services.repository_service.RepositoryRepository") as repo_repo, \
                patch("services.repository_service.ServiceLifecycleService") as lifecycle, \
                patch("services.repository_service.ResourceRepository") as resource_repo:
            repo_repo.get_by_app_id.return_value = repos
            lifecycle.build_context.return_value = MagicMock()
            lifecycle.warnings_for_silo.return_value = []
            RepositoryService.get_repositories_list(1, db)
        assert db.query.call_count == 2
