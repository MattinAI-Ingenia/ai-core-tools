import uuid
from typing import Annotated, List, Optional

from fastapi import APIRouter, Depends, HTTPException, Query, Response, status
from lks_idprovider import AuthContext
from sqlalchemy.orm import Session

from db.database import get_db
from routers.controls.role_authorization import AppRole, has_min_role, require_min_role
from schemas.memory_schemas import (
    DefaultPromptSchema,
    MemoryCreateSchema,
    MemoryDetailSchema,
    MemoryFactSchema,
    MemoryFactUpdateSchema,
    MemoryFactsPageSchema,
    MemoryListItemSchema,
    MemoryUpdateSchema,
)
from routers.controls.purge_incomplete import purge_incomplete_http_error
from services.memory_errors import (
    MemoryConflictError,
    MemoryDescriptionRequiredError,
    MemoryPurgeIncompleteError,
    MemoryStoreUnavailableError,
)
from services.memory_service import MemoryService
from tools.memory.settings import get_default_extraction_prompt
from utils.error_handlers import AuthorizationError, ValidationError
from utils.logger import get_logger
from .auth_utils import get_current_user_oauth

logger = get_logger(__name__)

MEMORY_NOT_FOUND_ERROR = "Memory not found"
_PURGE_INCOMPLETE_MSG = "Memory data removal is incomplete (agent links are already detached); retry the request shortly."

memories_router = APIRouter()


def _purge_incomplete(exc: MemoryPurgeIncompleteError) -> HTTPException:
    logger.warning("memory purge incomplete failed_silos=%d", len(exc.failed_ids))
    return purge_incomplete_http_error(_PURGE_INCOMPLETE_MSG)


@memories_router.get("/", summary="List memories", response_model=List[MemoryListItemSchema])
def list_memories(
    app_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
):
    """List the memories of an app."""
    return MemoryService.list_memories(db, app_id)


@memories_router.get("/default-prompt", summary="Default extraction prompt", response_model=DefaultPromptSchema)
def get_default_prompt(
    app_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
):
    """Default extraction prompt, to preload the create form."""
    return DefaultPromptSchema(extraction_prompt=get_default_extraction_prompt())


@memories_router.get("/{memory_id}", summary="Get memory details", response_model=MemoryDetailSchema)
def get_memory(
    app_id: int,
    memory_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
):
    """Get one memory of the app, with the agents that use it."""
    detail = MemoryService.get_memory_detail(db, app_id, memory_id)
    if detail is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, MEMORY_NOT_FOUND_ERROR)
    return detail


@memories_router.post("/", summary="Create memory", response_model=MemoryDetailSchema,
                      status_code=status.HTTP_201_CREATED)
def create_memory(
    app_id: int,
    data: MemoryCreateSchema,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("editor"))],
):
    """Create a memory."""
    try:
        return MemoryService.create_memory(db, app_id, data, can_admin=has_min_role(role, AppRole.ADMINISTRATOR))
    except AuthorizationError as e:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(e))
    except ValidationError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e))
    except MemoryConflictError as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e))


@memories_router.put("/{memory_id}", summary="Update memory", response_model=MemoryDetailSchema)
def update_memory(
    app_id: int,
    memory_id: int,
    data: MemoryUpdateSchema,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("editor"))],
):
    """Update a memory (scope, vector DB and embedding service are immutable)."""
    try:
        detail = MemoryService.update_memory(
            db, app_id, memory_id, data, can_admin=has_min_role(role, AppRole.ADMINISTRATOR))
    except AuthorizationError as e:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(e))
    except ValidationError as e:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(e))
    except MemoryDescriptionRequiredError as e:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, str(e))
    except MemoryConflictError as e:
        raise HTTPException(status.HTTP_409_CONFLICT, str(e))
    if detail is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, MEMORY_NOT_FOUND_ERROR)
    return detail


def _unavailable() -> HTTPException:
    return purge_incomplete_http_error("Memory store unavailable; retry shortly.")


# A DB lock/statement timeout (OperationalError) is mapped to 503 + Retry-After by the global handler in main.py.
@memories_router.get("/{memory_id}/facts", summary="List the facts of a memory visible to the caller",
                     response_model=MemoryFactsPageSchema)
def list_memory_facts(
    app_id: int,
    memory_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
    limit: int = Query(50, ge=1, le=100),
    cursor: Optional[uuid.UUID] = Query(None),
):
    """Keyset page (ascending fact id, not chronological) of the caller's own ``user`` silo or the ``open`` silo."""
    try:
        page = MemoryService.list_visible_facts(
            db, app_id, memory_id, int(auth_context.identity.id), has_min_role(role, AppRole.ADMINISTRATOR),
            limit, None if cursor is None else str(cursor))
    except MemoryStoreUnavailableError:
        raise _unavailable()
    if page is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, MEMORY_NOT_FOUND_ERROR)
    return page


@memories_router.delete("/{memory_id}/facts/{fact_id}", summary="Delete one fact of a memory",
                        status_code=status.HTTP_204_NO_CONTENT)
def delete_memory_fact(
    app_id: int,
    memory_id: int,
    fact_id: str,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
):
    """Delete a fact from the caller's visible silo (own ``user`` silo: any role; ``open`` silo: ADMINISTRATOR+)."""
    try:
        canonical: Optional[str] = str(uuid.UUID(fact_id))
    except ValueError:
        canonical = None  # not a fact id: the service still applies the 403 / memory 404 checks, then answers 404
    try:
        deleted = MemoryService.delete_visible_fact(
            db, app_id, memory_id, int(auth_context.identity.id), has_min_role(role, AppRole.ADMINISTRATOR),
            canonical)
    except AuthorizationError as e:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(e))
    except MemoryStoreUnavailableError:
        raise _unavailable()
    if deleted is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, MEMORY_NOT_FOUND_ERROR)
    if not deleted:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory fact not found")
    return Response(status_code=status.HTTP_204_NO_CONTENT)


@memories_router.put("/{memory_id}/facts/{fact_id}", summary="Edit one fact of a memory",
                     response_model=MemoryFactSchema)
def update_memory_fact(
    app_id: int,
    memory_id: int,
    fact_id: str,
    data: MemoryFactUpdateSchema,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("viewer"))],
):
    """Edit a fact's text in the caller's visible silo (own ``user`` silo: any role; ``open`` silo: ADMINISTRATOR+).

    The new text is re-embedded with the silo's embedding service (retired one: 409); the id and metadata are kept.
    """
    try:
        canonical: Optional[str] = str(uuid.UUID(fact_id))
    except ValueError:
        canonical = None  # not a fact id: the service still applies the 403 / memory 404 checks, then answers 404
    try:
        updated = MemoryService.update_visible_fact(
            db, app_id, memory_id, int(auth_context.identity.id), has_min_role(role, AppRole.ADMINISTRATOR),
            canonical, data.text)
    except AuthorizationError as e:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(e))
    except MemoryStoreUnavailableError:
        raise _unavailable()
    if updated is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, MEMORY_NOT_FOUND_ERROR)
    if not updated:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Memory fact not found")
    return MemoryFactSchema(id=canonical, text=data.text)


# Sync ``def``: the purge is blocking, so FastAPI runs these two in the thread pool (off the event loop).
@memories_router.delete("/{memory_id}", summary="Delete memory")
def delete_memory(
    app_id: int,
    memory_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("administrator"))],
):
    """Delete a memory with everything stored in it (every user/key) and its agent links."""
    try:
        deleted = MemoryService.delete_memory(db, app_id, memory_id)
    except MemoryPurgeIncompleteError as e:
        raise _purge_incomplete(e)
    if not deleted:
        raise HTTPException(status.HTTP_404_NOT_FOUND, MEMORY_NOT_FOUND_ERROR)
    return {"message": "Memory deleted successfully"}


@memories_router.post("/{memory_id}/reset", summary="Reset memory")
def reset_memory(
    app_id: int,
    memory_id: int,
    auth_context: Annotated[AuthContext, Depends(get_current_user_oauth)],
    db: Annotated[Session, Depends(get_db)],
    role: Annotated[AppRole, Depends(require_min_role("administrator"))],
):
    """Erase everything stored in a memory (all users/keys); the memory and its agent links stay."""
    db.commit()  # same cached session as the role check: end its transaction, no idle-in-transaction during purge
    try:
        found = MemoryService.reset_memory(app_id, memory_id)
    except MemoryPurgeIncompleteError as e:
        raise _purge_incomplete(e)
    if not found:
        raise HTTPException(status.HTTP_404_NOT_FOUND, MEMORY_NOT_FOUND_ERROR)
    return {"message": "Memory reset successfully"}
