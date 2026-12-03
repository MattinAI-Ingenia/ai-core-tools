"""Typed errors that turn provider failures into actionable chat errors.

These are structural failures (dead key, exhausted credits, inconsistent index): retrying
will not fix them, so the turn is cut with a red, translatable error that can carry a repair
link (see the streaming service's `service_failure` error kind). Transient failures keep
today's graceful degradation.
"""

from utils.error_handlers import AppError
from utils.provider_errors import ProviderError


class ServiceCallFailedError(AppError):
    """A provider call failed in a way the service configuration must fix."""

    def __init__(self, *, message: str, code: str, service_name=None, app_id=None, target_id=None):
        super().__init__(message, code, 500)
        self.service_name = service_name
        self.app_id = app_id
        self.target_id = target_id

    def to_dict(self) -> dict:
        return {
            "message": self.message,
            "code": self.error_code,
            "service_name": self.service_name,
            "app_id": self.app_id,
            "target_id": self.target_id,
        }


def agent_service_failure(agent, error: ProviderError) -> ServiceCallFailedError:
    """The agent's own LLM is dead (key/quota): fix = change the agent's AIService."""
    service = getattr(agent, "ai_service", None)
    service_name = getattr(service, "description", None) or getattr(service, "name", None)
    return ServiceCallFailedError(
        message=f"AI service '{service_name or 'unknown'}' is failing: {error.message}",
        code="AGENT_SERVICE_FAILED",
        service_name=service_name,
        app_id=getattr(agent, "app_id", None),
        target_id=getattr(agent, "agent_id", None),
    )


def silo_service_failure(silo_id: int, error: ProviderError, service_name=None, app_id=None) -> ServiceCallFailedError:
    """A LightRAG silo's query-time service is dead: fix = change the silo's service."""
    return ServiceCallFailedError(
        message=f"Knowledge silo {silo_id} failed: {error.message}",
        code="SILO_SERVICE_FAILED",
        service_name=service_name,
        app_id=app_id,
        target_id=silo_id,
    )


def silo_index_inconsistent(silo_id: int, detail: str, app_id=None) -> ServiceCallFailedError:
    """The silo's index is in an inconsistent state: fix = rebuild the vectors."""
    return ServiceCallFailedError(
        message=f"Knowledge silo {silo_id} index is inconsistent: {detail}",
        code="SILO_INDEX_INCONSISTENT",
        service_name=None,
        app_id=app_id,
        target_id=silo_id,
    )
