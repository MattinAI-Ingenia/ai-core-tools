"""A saved service's connection test updates its health (and so every agent that uses it)."""
from unittest.mock import MagicMock, patch

from models.ai_service import AIService
from models.embedding_service import EmbeddingService
from services.ai_service_service import AIServiceService
from services.embedding_service_service import EmbeddingServiceService

EMB = {"provider": "OpenAI", "description": "m", "api_key": "sk-test", "endpoint": None}  # pragma: allowlist secret


class _Rejected(Exception):
    status_code = 401


def test_embedding_test_success_clears_the_failure():
    with patch("tools.embeddingTools.get_embeddings_model", return_value=MagicMock()), \
            patch("services.embedding_service_service.ServiceHealthService") as health:
        result = EmbeddingServiceService.test_connection_with_config(EMB, 7)
    assert result["status"] == "success"
    health.record_test_outcome.assert_called_once_with(EmbeddingService, 7)


def test_embedding_test_rejection_is_recorded():
    model = MagicMock()
    model.embed_query.side_effect = _Rejected("401")
    with patch("tools.embeddingTools.get_embeddings_model", return_value=model), \
            patch("services.embedding_service_service.ServiceHealthService") as health:
        result = EmbeddingServiceService.test_connection_with_config(EMB, 7)
    assert result["status"] == "error"
    (model_cls, service_id, exc, _label), _ = health.record_test_outcome.call_args
    assert (model_cls, service_id, type(exc)) == (EmbeddingService, 7, _Rejected)


def test_ai_test_success_and_rejection():
    cfg = {"provider": "OpenAI", "description": "gpt", "api_key": "sk-test", "endpoint": None}  # pragma: allowlist secret
    llm = MagicMock()
    with patch("services.ai_service_service.create_llm_from_service", return_value=llm), \
            patch("services.ai_service_service.ServiceHealthService") as health:
        assert AIServiceService.test_connection_with_config(cfg, 3)["status"] == "success"
        health.record_test_outcome.assert_called_once_with(AIService, 3)
        health.reset_mock()
        llm.invoke.side_effect = _Rejected("401")
        assert AIServiceService.test_connection_with_config(cfg, 3)["status"] == "error"
        assert health.record_test_outcome.call_args.args[:2] == (AIService, 3)


def test_unsaved_test_records_nothing():
    with patch("tools.embeddingTools.get_embeddings_model", return_value=MagicMock()), \
            patch("services.embedding_service_service.ServiceHealthService") as health:
        EmbeddingServiceService.test_connection_with_config(EMB)
    health.record_test_outcome.assert_called_once_with(EmbeddingService, None)
