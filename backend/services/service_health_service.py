from datetime import datetime
from typing import Any, Dict, Optional, Type, Union

from db.database import SessionLocal
from models.ai_service import AIService
from models.embedding_service import EmbeddingService
from utils.logger import get_logger
from utils.provider_errors import ProviderError

logger = get_logger(__name__)

ServiceModel = Type[Union[AIService, EmbeddingService]]


class ServiceHealthService:
    """Records provider failures on the service that caused them, so a revoked key or an
    exhausted quota is visible on the service (and everything using it) instead of only in logs.

    Writes go through their own short session: callers are usually mid-way through a failing
    operation whose transaction may be rolled back, and the failure must survive that.
    Bulk updates are used on purpose, so ``track_service_health``'s reconfigure hook (which
    clears the error when settings change) does not fire for these writes.
    """

    @staticmethod
    def record_failure(model: ServiceModel, service: Optional[Any], error: ProviderError) -> None:
        """Store ``error`` on ``service`` (a loaded AIService / EmbeddingService) when its fix is
        on the service (key, quota)."""
        service_id = getattr(service, "service_id", None)
        if not service_id or not error.concerns_service:
            return
        session = SessionLocal()
        try:
            session.query(model).filter(model.service_id == service_id).update(
                {model.last_error: error.message, model.last_error_at: datetime.now()},
                synchronize_session=False,
            )
            session.commit()
        except Exception as exc:
            session.rollback()
            logger.warning("Could not record failure on %s %s: %s", model.__name__, service_id, exc)
        finally:
            session.close()

    @staticmethod
    def record_success(model: ServiceModel, service: Optional[Any]) -> None:
        """Clear a recorded failure after ``service`` worked again.

        Checks the caller's loaded instance first, so the usual healthy case costs no query.
        """
        if service is None or not getattr(service, "last_error", None):
            return
        ServiceHealthService._clear(model, service.service_id)

    @staticmethod
    def _clear(model: ServiceModel, service_id: int) -> None:
        session = SessionLocal()
        try:
            session.query(model).filter(
                model.service_id == service_id, model.last_error.isnot(None)
            ).update({model.last_error: None, model.last_error_at: None}, synchronize_session=False)
            session.commit()
        except Exception as exc:
            session.rollback()
            logger.warning("Could not clear failure on %s %s: %s", model.__name__, service_id, exc)
        finally:
            session.close()

    @staticmethod
    def record_test_outcome(model: ServiceModel, service_id: Optional[int], exc: Optional[BaseException] = None,
                            label: str = "Service") -> None:
        """Reflect a connection test of a SAVED service: success clears its recorded failure; a
        provider rejection (key, quota) records it, like a failing pipeline would. Timeouts and
        other transient errors change nothing. No-op without a service_id (unsaved form values).
        """
        if not service_id:
            return
        if exc is None:
            ServiceHealthService._clear(model, service_id)
            return
        from types import SimpleNamespace

        from utils.provider_errors import classify_provider_error

        ServiceHealthService.record_failure(
            model, SimpleNamespace(service_id=service_id), classify_provider_error(exc, label)
        )

    @staticmethod
    def tested_service_id(stored: Optional[Any], service_id: Optional[int], provider: Any,
                          model_name: Any, endpoint: Any) -> Optional[int]:
        """The saved service a form test speaks for: only when the provider, model and endpoint still
        match what is saved (otherwise the test ran on edited values and says nothing about it)."""
        if not stored or not service_id:
            return None
        same = (stored.provider == provider and stored.description == model_name
                and (stored.endpoint or "") == (endpoint or ""))
        return service_id if same else None

    @staticmethod
    def build_silo_health(silo: Optional[Any]) -> Dict[str, Any]:
        """Health of a silo: its own index error wins; otherwise the first failing service it uses."""
        return ServiceHealthService.build_health(
            ("embedding_service", getattr(silo, "embedding_service", None)),
            ("extract_service", getattr(silo, "extract_service", None)),
            ("keywords_service", getattr(silo, "keywords_service", None)),
            silo_error=getattr(silo, "last_error", None),
            silo_error_at=getattr(silo, "last_error_at", None),
        )

    @staticmethod
    def build_health(*pairs, silo_error: Optional[str] = None, silo_error_at: Optional[Any] = None) -> Dict[str, Any]:
        """Compute the health payload for a resource's dependencies.

        ``pairs`` are ``(source, service)`` where the service may be an ORM object or a plain
        dict (the agent list serializer reuses the repository's service dict). ``silo_error``
        wins over service errors: an inconsistent index needs a rebuild, not a config change.
        """
        if isinstance(silo_error, str) and silo_error:
            return {"status": "warning", "source": "silo", "message": silo_error, "since": silo_error_at}
        for source, service in pairs:
            if service is None:
                continue
            if isinstance(service, dict):
                message, since = service.get("last_error"), service.get("last_error_at")
            else:
                message, since = service.last_error, getattr(service, "last_error_at", None)
            if isinstance(message, str) and message:
                return {"status": "warning", "source": source, "message": message, "since": since}
        return {"status": "ok", "source": None, "message": None, "since": None}

    @staticmethod
    def record_agent_success(agent: Optional[Any]) -> None:
        """Clear a recorded failure on the agent's LLM after a successful turn (cheap when healthy)."""
        ServiceHealthService.record_success(AIService, getattr(agent, "ai_service", None))

    @staticmethod
    def record_or_raise_agent_failure(agent: Optional[Any], exc: BaseException, ai_service: Optional[Any] = None) -> None:
        """On a failed agent turn: record structural provider errors on the agent's service and
        re-raise them as ServiceCallFailedError. Non-provider exceptions pass through untouched
        (they are our bugs, not the service's) and transient ones keep today's graceful behavior.

        ``ai_service`` overrides whose service gets recorded (App Chat: the hidden internal
        agent owns none; the turn's chosen service is the real failure) — and the raised
        error carries no target_id, because there is no agent page to link to.
        """
        from utils.provider_errors import classify_provider_error
        from utils.service_failure_errors import agent_service_failure

        err = classify_provider_error(exc, "AI service")
        if not err.concerns_service or err.is_transient:
            return
        service = ai_service if ai_service is not None else getattr(agent, "ai_service", None)
        ServiceHealthService.record_failure(AIService, service, err)
        if ai_service is None:
            raise agent_service_failure(agent, err) from exc
        from utils.service_failure_errors import ServiceCallFailedError

        name = getattr(ai_service, "description", None) or getattr(ai_service, "name", None)
        raise ServiceCallFailedError(
            message=f"AI service '{name or 'unknown'}' is failing: {err.message}",
            code="AGENT_SERVICE_FAILED",
            service_name=name,
            app_id=getattr(agent, "app_id", None),
            target_id=None,
        ) from exc
