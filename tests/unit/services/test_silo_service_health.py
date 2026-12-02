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


class TestSiloDetailVectorState:
    def _detail_silo(self, **overrides):
        silo = _silo(**overrides)
        for attr, value in (
            ("lightrag_vector_db_type", "QDRANT"), ("lightrag_chunk_strategy", None),
            ("lightrag_chunk_token_size", None), ("lightrag_chunk_overlap_token_size", None),
            ("lightrag_language", None), ("lightrag_entity_extract_max_gleaning", None),
            ("lightrag_max_source_ids_per_entity", None), ("lightrag_max_source_ids_per_relation", None),
            ("lightrag_entity_types", None), ("lightrag_entity_types_mode", None),
            ("metadata_definition_id", None), ("indexing_service_id", None),
            ("vlm_service_id", None), ("source_label_fields", None),
            ("transcription_service_id", None), ("video_ai_service_id", None),
        ):
            setattr(silo, attr, value)
        return silo

    def _detail(self, silo=None, check_result=None, check_raises=False):
        db = MagicMock()
        silo = silo or self._detail_silo()
        with patch.object(SiloService, "get_silo", return_value=silo), \
                patch.object(SiloService, "count_docs_in_silo", return_value=1), \
                patch("services.silo_service.SiloRepository.get_form_data_for_silo",
                      return_value={"output_parsers": [], "embedding_services": [],
                                    "system_embedding_services": [], "ai_services": []}), \
                patch("services.silo_service.ServiceLifecycleService") as lifecycle, \
                patch("services.silo_service.SiloService.media_ai_service_options", return_value=[]), \
                patch("services.lightrag_rebuild_service.LightRagRebuildService.check_vector_consistency") as check:
            lifecycle.build_context.return_value = MagicMock()
            lifecycle.warning_days = MagicMock(return_value=30)
            lifecycle.option_fields.return_value = {}
            if check_raises:
                check.side_effect = RuntimeError("qdrant down")
            else:
                check.return_value = check_result
            return SiloService.get_silo_detail(1, 66, db)

    def test_missing_state_and_counts_are_exposed(self):
        detail = self._detail(check_result={
            "state": "missing",
            "expected": {"entities": 407, "relations": 2519, "chunks": 452},
            "actual": {"entities": 0, "relations": 0, "chunks": 0},
        })
        assert detail.vector_state == "missing"
        assert detail.vector_counts["expected"]["entities"] == 407
        assert detail.vector_counts["actual"]["chunks"] == 0

    def test_check_failure_fails_open(self):
        detail = self._detail(check_raises=True)
        assert detail.vector_state is None and detail.vector_counts is None

    def test_non_lightrag_silo_skips_the_check(self):
        silo = self._detail_silo()
        silo.vector_db_type = "PGVECTOR"
        db = MagicMock()
        with patch.object(SiloService, "get_silo", return_value=silo), \
                patch.object(SiloService, "count_docs_in_silo", return_value=1), \
                patch("services.silo_service.SiloRepository.get_form_data_for_silo",
                      return_value={"output_parsers": [], "embedding_services": [],
                                    "system_embedding_services": [], "ai_services": []}), \
                patch("services.silo_service.ServiceLifecycleService") as lifecycle, \
                patch("services.silo_service.SiloService.media_ai_service_options", return_value=[]), \
                patch("services.lightrag_rebuild_service.LightRagRebuildService.check_vector_consistency") as check:
            lifecycle.build_context.return_value = MagicMock()
            lifecycle.warning_days = MagicMock(return_value=30)
            lifecycle.option_fields.return_value = {}
            detail = SiloService.get_silo_detail(1, 66, db)
            check.assert_not_called()
            assert detail.vector_state is None
