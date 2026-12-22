"""Memory CRUD, reset and delete.

Anything that purges vector collections (``delete_memory``, ``reset_memory``) can take minutes: purge work
ALWAYS runs on its own ``SessionLocal`` (never the request session) and callers must run these methods off the
event loop (sync ``def`` endpoint or ``asyncio.to_thread``). Role checks belong to the router; ADMINISTRATOR-only rules
that depend on stored state (open-scope fact edit/delete, enabling or lowering the fact cap) take a ``can_admin``
flag the router computes with ``has_min_role``.
"""
import time
import unicodedata
from datetime import datetime, timezone
from typing import Dict, List, Optional

from sqlalchemy.exc import IntegrityError, OperationalError, SQLAlchemyError
from sqlalchemy.orm.exc import ObjectDeletedError, StaleDataError
from sqlalchemy.orm import Session

from db.database import SessionLocal
from models.memory import Memory
from repositories.ai_service_repository import AIServiceRepository
from repositories.embedding_service_repository import EmbeddingServiceRepository
from repositories.internal_chat_repository import set_local_timeouts
from repositories.memory_repository import MemoryRepository
from tools.memory.fact_cap import valid_recall_count, valid_score
from tools.memory.settings import can_read, can_write, effective_access, effective_description
from schemas.memory_schemas import (
    MemoryAgentRefSchema,
    MemoryCreateSchema,
    MemoryDetailSchema,
    MemoryFactSchema,
    MemoryFactsPageSchema,
    MemoryListItemSchema,
    MemoryUpdateSchema,
)
from services.memory_errors import (
    MemoryConflictError,
    MemoryDescriptionRequiredError,
    MemoryPurgeIncompleteError,
    MemoryStoreUnavailableError,
)
from services.memory_silo_service import MemorySiloService
from services.silo_service import SiloService
from utils.error_handlers import AuthorizationError, DatabaseError, ValidationError
from utils.logger import get_logger
from utils.service_lifecycle import (
    SERVICE_KIND_AI,
    SERVICE_KIND_EMBEDDING,
    RetiredServiceAssignmentError,
    ServiceRetiredError,
    ensure_assignable,
    ensure_service_active,
)
from utils.vector_db_immutability import assert_embedding_service_immutable, assert_vector_db_type_immutable

logger = get_logger(__name__)

_DUPLICATE_NAME_MSG = "A memory with this name already exists in this app"
_NAME_CONSTRAINT = "uq_memory_app_lower_name"
_MEMORY_NAME_MAX_LEN = Memory.name.type.length  # String(100)
_FORBIDDEN_NAME_CATEGORIES = ("Cc", "Cf", "Cs", "Zl", "Zp")  # same as hash_external_id
_RETRYABLE_SQLSTATES = ("55P03", "57014", "40P01")  # lock_timeout, statement_timeout, deadlock


def _pg_code(exc: SQLAlchemyError) -> Optional[str]:
    orig = getattr(exc, "orig", None)
    return getattr(orig, "pgcode", None) or getattr(orig, "sqlstate", None)


def _is_duplicate_name(exc: IntegrityError) -> bool:
    diag = getattr(getattr(exc, "orig", None), "diag", None)
    return getattr(diag, "constraint_name", None) == _NAME_CONSTRAINT


def _int_or_none(value: object) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _parse_created_at(value: object) -> Optional[datetime]:
    """Fact metadata ``created_at`` is a naive UTC ISO string; anything else -> None."""
    try:
        parsed = datetime.fromisoformat(value)  # type: ignore[arg-type]
    except (TypeError, ValueError):
        return None
    return parsed.replace(tzinfo=timezone.utc) if parsed.tzinfo is None else parsed


_CAP_ADMIN_MSG = "Only administrators can enable or lower the fact cap"


def _cap_needs_admin(stored: Optional[int], new: Optional[int]) -> bool:
    """DT-8: enabling (stored NULL -> a value) or lowering (a value below the stored one) the fact cap."""
    return new is not None and (stored is None or new < stored)


class MemoryService:
    """Business logic for Memory entities."""

    # ---- helpers ----

    @staticmethod
    def _check_embedding_service(db: Session, app_id: int, service_id: int) -> None:
        """App-owned or system embedding service that is not retired (create only: it is immutable)."""
        service = EmbeddingServiceRepository.get_by_id(db, service_id)
        SiloService.ensure_embedding_service_owned(service, app_id)
        try:
            ensure_assignable(service, None, "embedding_service_id", SERVICE_KIND_EMBEDDING)
        except RetiredServiceAssignmentError as exc:
            raise ValidationError(str(exc)) from exc

    @staticmethod
    def _check_ai_service(db: Session, app_id: int, service_id: int, current_id: Optional[int]) -> None:
        """App-owned or system AI service; a retired one can only be kept, not newly selected."""
        service = AIServiceRepository.get_by_id(db, service_id)
        if service is None or service.app_id not in (None, app_id):
            # Same message for missing and foreign services: no cross-tenant id probing.
            raise ValidationError("ai_service_id does not exist or does not belong to this app")
        try:
            ensure_assignable(service, current_id, "ai_service_id", SERVICE_KIND_AI)
        except RetiredServiceAssignmentError as exc:
            raise ValidationError(str(exc)) from exc

    @staticmethod
    def _name_taken(db: Session, app_id: int, name: str, exclude_id: Optional[int] = None) -> bool:
        existing = MemoryRepository.get_by_name_and_app_id(db, name, app_id)
        return existing is not None and existing.memory_id != exclude_id

    @staticmethod
    def _detail(db: Session, memory: Memory) -> MemoryDetailSchema:
        """Detail with explicit queries (never the lazy ``silos`` / ``agent_associations`` relationships)."""
        silos = MemoryRepository.count_silos_for_memory(db, memory.memory_id, memory.app_id)
        agents = [MemoryAgentRefSchema(agent_id=i, name=n, access=a,
                                       effective_access=effective_access(a, memory.default_access))
                  for i, n, a in MemoryRepository.list_agents_for_memory(db, memory.memory_id, memory.app_id)]
        detail = MemoryDetailSchema.model_validate(memory)
        detail.silo_count = silos
        detail.agent_count = len(agents)
        detail.agents = agents
        return detail

    # ---- reads ----

    @staticmethod
    def list_memories(db: Session, app_id: int) -> List[MemoryListItemSchema]:
        """List an app's memories with silo/agent counts (two grouped queries, no N+1)."""
        silos = MemoryRepository.count_silos_by_memory(db, app_id)
        agents = MemoryRepository.count_agents_by_memory(db, app_id)
        items = []
        for memory in MemoryRepository.get_all_by_app_id(db, app_id):
            item = MemoryListItemSchema.model_validate(memory)
            item.silo_count = silos.get(memory.memory_id, 0)
            item.agent_count = agents.get(memory.memory_id, 0)
            items.append(item)
        return items

    @staticmethod
    def get_memory_detail(db: Session, app_id: int, memory_id: int) -> Optional[MemoryDetailSchema]:
        """Memory detail with its agents (None when missing or in another app)."""
        memory = MemoryRepository.get_by_id_and_app_id(db, memory_id, app_id)
        return None if memory is None else MemoryService._detail(db, memory)

    @staticmethod
    def _visible_silo(db: Session, memory: Memory, user_id: int):
        """The caller's own silo of the memory (``u:<caller>`` / ``o``), or None when not materialised.

        Never passes an external-id hash (``e:`` silos are unreachable) and never creates a silo.
        """
        key = MemorySiloService.resolve_silo_key(memory, user_id=user_id)
        return None if key is None else MemorySiloService.get_silo_for_key(db, memory.memory_id, memory.app_id, key)

    @staticmethod
    def list_visible_facts(db: Session, app_id: int, memory_id: int, user_id: int, can_admin: bool,
                           limit: int, cursor: Optional[str]) -> Optional[MemoryFactsPageSchema]:
        """One page of the facts the caller can see (own ``user`` silo, or the common ``open`` one).

        Returns:
            None when the memory is not in the app.

        Raises:
            MemoryStoreUnavailableError: the vector store failed.
        """
        memory = MemoryRepository.get_by_id_and_app_id(db, memory_id, app_id)
        if memory is None:
            return None
        scope = memory.scope
        page = MemoryFactsPageSchema(scope=scope, can_delete=scope == 'user' or can_admin,
                                     can_edit=scope == 'user' or can_admin)
        silo = MemoryService._visible_silo(db, memory, user_id)
        if silo is None:
            return page
        silo_id, vector_db_type = silo.silo_id, silo.vector_db_type
        try:
            rows, page.next_cursor = MemorySiloService.list_facts(db, memory_id, silo_id, vector_db_type, limit,
                                                                  cursor)
        except SQLAlchemyError:
            db.rollback()
            raise
        except Exception as exc:
            logger.error("memory facts list failed memory_id=%s silo_id=%s error=%s",
                         memory_id, silo_id, type(exc).__name__)
            raise MemoryStoreUnavailableError() from None
        agent_ids = sorted({a for _id, _text, meta in rows if (a := _int_or_none(meta.get('agent_id'))) is not None})
        names = MemoryRepository.get_agent_names(db, app_id, agent_ids)
        for fact_id, text, meta in rows:
            agent_id = _int_or_none(meta.get('agent_id'))
            page.items.append(MemoryFactSchema(
                id=fact_id, text=text, created_at=_parse_created_at(meta.get('created_at')),
                agent_id=agent_id, agent_name=names.get(agent_id),
                score=valid_score(meta.get('score')), recall_count=valid_recall_count(meta.get('recall_count'))))
        logger.info("memory facts listed memory_id=%s silo_id=%s count=%d", memory_id, silo_id, len(page.items))
        return page

    @staticmethod
    def delete_visible_fact(db: Session, app_id: int, memory_id: int, user_id: int, can_admin: bool,
                            fact_id: Optional[str]) -> Optional[bool]:
        """Delete one fact of the caller's visible silo (``fact_id`` is a canonical UUID string, or None when the client sent a non-UUID).

        Returns:
            None when the memory is not in the app; False when the fact is not in the visible silo; True if deleted.

        Raises:
            AuthorizationError: ``open`` scope and the caller is not ADMINISTRATOR+ (checked before the id lookup).
            MemoryStoreUnavailableError: the vector store failed.
            OperationalError: lock timeout (propagates to the router).
        """
        memory = MemoryRepository.get_by_id_and_app_id(db, memory_id, app_id)
        if memory is None:
            return None
        if memory.scope == 'open' and not can_admin:
            raise AuthorizationError("Only administrators can delete facts of an open memory")
        silo = MemoryService._visible_silo(db, memory, user_id)
        if silo is None or fact_id is None:  # nothing to look up: no lock, no store call
            return False
        silo_id, vector_db_type = silo.silo_id, silo.vector_db_type
        try:
            deleted = MemorySiloService.delete_fact(db, memory_id, silo_id, vector_db_type, fact_id)
        except SQLAlchemyError:
            raise
        except Exception as exc:
            logger.error("memory fact delete failed memory_id=%s silo_id=%s error=%s",
                         memory_id, silo_id, type(exc).__name__)
            raise MemoryStoreUnavailableError() from None
        logger.info("memory fact delete memory_id=%s silo_id=%s deleted=%s", memory_id, silo_id, deleted)
        return deleted

    @staticmethod
    def update_visible_fact(db: Session, app_id: int, memory_id: int, user_id: int, can_admin: bool,
                            fact_id: Optional[str], text: str) -> Optional[bool]:
        """Edit one fact of the caller's visible silo (re-embedded with the silo's embedding service).

        Same visibility/permissions as :meth:`delete_visible_fact`: own ``user`` silo (any role) or the ``open``
        one (ADMINISTRATOR+). The embedding service must be active: a retired one raises ``ServiceRetiredError``
        (mapped to 409 by the global handler).

        Returns:
            None when the memory is not in the app; False when the fact is not in the visible silo; True if edited.

        Raises:
            AuthorizationError: ``open`` scope and the caller is not ADMINISTRATOR+ (checked before the id lookup).
            MemoryStoreUnavailableError: the vector store or the embedding provider failed.
            OperationalError: lock timeout (propagates to the router).
        """
        memory = MemoryRepository.get_by_id_and_app_id(db, memory_id, app_id)
        if memory is None:
            return None
        if memory.scope == 'open' and not can_admin:
            raise AuthorizationError("Only administrators can edit facts of an open memory")
        silo = MemoryService._visible_silo(db, memory, user_id)
        if silo is None or fact_id is None:  # nothing to look up: no lock, no store call
            return False
        try:
            ensure_service_active(silo.embedding_service, SERVICE_KIND_EMBEDDING)
        except ServiceRetiredError:
            db.rollback()  # never block the caller's session on a retired service
            raise
        try:
            updated = MemorySiloService.update_fact(db, silo, fact_id, text)
        except SQLAlchemyError:
            raise
        except Exception as exc:
            logger.error("memory fact update failed memory_id=%s silo_id=%s error=%s",
                         memory_id, silo.silo_id, type(exc).__name__)
            raise MemoryStoreUnavailableError() from None
        logger.info("memory fact update memory_id=%s silo_id=%s updated=%s", memory_id, silo.silo_id, updated)
        return updated

    @staticmethod
    def build_public_identity(
        db: Session, app_id: int, entries: Dict[str, Optional[str]], exclude: Optional[bool]
    ) -> dict:
        """Build the public API memory identity (the ``user_context`` entry read by the recall tools).

        Args:
            entries: ``{memory name: sha256 of the external id, or None when the id was empty}``.
            exclude: requested conversation exclusion (None = keep).

        Every name is resolved (case-insensitively, within the app, one query) even when its id is empty; only
        then are empty-id entries dropped. Error messages never echo names or ids.

        Raises:
            ValidationError: bad, duplicate (differing only by case) or unknown name.
            DatabaseError: the resolution query failed.
        """
        unknown = ValidationError("Invalid memories: unknown memory name")
        lowered: Dict[str, Optional[str]] = {}
        for name, digest in entries.items():
            if (not isinstance(name, str) or not name.strip() or len(name) > _MEMORY_NAME_MAX_LEN
                    or any(unicodedata.category(c) in _FORBIDDEN_NAME_CATEGORIES for c in name)):
                raise unknown
            key = name.lower()
            if key in lowered:
                raise ValidationError("Invalid memories: duplicate memory name")
            lowered[key] = digest
        if not lowered:
            return {"external_ids": {}, "exclude": exclude}
        try:
            ids = MemoryRepository.get_ids_by_lower_names(db, app_id, list(lowered))
        except SQLAlchemyError as exc:
            db.rollback()
            logger.error("Public memory name resolution failed: %s", type(exc).__name__)
            raise DatabaseError("Memory resolution unavailable", operation="resolve_memory_names") from None
        if any(k not in ids for k in lowered):
            raise unknown
        return {"external_ids": {ids[k]: d for k, d in lowered.items() if d is not None}, "exclude": exclude}

    # ---- writes ----

    @staticmethod
    def create_memory(db: Session, app_id: int, data: MemoryCreateSchema,
                      can_admin: bool = False) -> MemoryDetailSchema:
        """Create a memory.

        Raises:
            AuthorizationError: a fact cap is set and the caller is not ADMINISTRATOR+.
            ValidationError: embedding/AI service missing, foreign, or retired (not selectable).
            MemoryConflictError: name already used in the app (case-insensitive).
        """
        if not can_admin and _cap_needs_admin(None, data.max_facts):
            raise AuthorizationError(_CAP_ADMIN_MSG)
        MemoryService._check_embedding_service(db, app_id, data.embedding_service_id)
        if data.ai_service_id is not None:
            MemoryService._check_ai_service(db, app_id, data.ai_service_id, None)
        if MemoryService._name_taken(db, app_id, data.name):
            raise MemoryConflictError(_DUPLICATE_NAME_MSG)
        memory = Memory(app_id=app_id, **data.model_dump())
        try:
            MemoryRepository.create(db, memory)
        except IntegrityError as exc:  # lost a race against uq_memory_app_lower_name
            db.rollback()
            if not _is_duplicate_name(exc):
                raise
            raise MemoryConflictError(_DUPLICATE_NAME_MSG) from exc
        return MemoryService._detail(db, memory)

    @staticmethod
    def update_memory(db: Session, app_id: int, memory_id: int,
                      data: MemoryUpdateSchema, can_admin: bool = False) -> Optional[MemoryDetailSchema]:
        """Update a memory; nothing changes when validation fails.

        Returns:
            The updated memory, or None if it does not exist in the app.

        Raises:
            AuthorizationError: enabling or lowering the fact cap without ADMINISTRATOR+ (nothing changes).
            ValidationError: scope / vector_db_type / embedding_service_id differ from the current value,
                or the AI service is missing, foreign or newly selected while retired.
            MemoryConflictError: name already used.
            MemoryDescriptionRequiredError: blank description while a link without its own description has
                effective read.
            OperationalError: the purge of the inheriting links timed out, nothing changed; it becomes 503 +
                ``Retry-After`` through the global handler in ``main.py``.
        """
        memory = MemoryRepository.get_by_id_and_app_id(db, memory_id, app_id)
        if memory is None:
            return None
        changes = data.model_dump(exclude_unset=True)
        # ponytail: unlocked read; an admin raise committed between this read and the commit can be overwritten by
        # an editor's value >= the one read (last writer wins, like every other field). FOR NO KEY UPDATE if it matters.
        if not can_admin and _cap_needs_admin(memory.max_facts, changes.get('max_facts')):
            raise AuthorizationError(_CAP_ADMIN_MSG)

        # Immutable whether or not silos exist (AD-11); sending the same value is accepted.
        assert_vector_db_type_immutable(memory.vector_db_type, changes.get('vector_db_type'), "memory")
        assert_embedding_service_immutable(memory.embedding_service_id, changes.get('embedding_service_id'), "memory")
        if changes.get('scope') is not None and changes['scope'] != memory.scope:
            raise ValidationError(
                "scope cannot be changed after a memory has been created. "
                "Delete and recreate the memory to use a different scope.")
        for field in ('scope', 'vector_db_type', 'embedding_service_id'):
            changes.pop(field, None)

        new_default = changes.get('default_access') or memory.default_access
        if 'description' in changes or 'default_access' in changes:
            new_description = changes['description'] if 'description' in changes else memory.description
            if not effective_description(new_description, None) and any(
                    can_read(effective_access(a, new_default))
                    for a in MemoryRepository.list_link_access_without_override(db, memory_id)):
                raise MemoryDescriptionRequiredError(
                    "The memory description is used by agents without their own description")
        lost_write = can_write(memory.default_access) and not can_write(new_default)  # before setattr

        if changes.get('ai_service_id') is not None:
            MemoryService._check_ai_service(db, app_id, changes['ai_service_id'], memory.ai_service_id)
        if changes.get('name') is not None and MemoryService._name_taken(db, app_id, changes['name'], memory_id):
            raise MemoryConflictError(_DUPLICATE_NAME_MSG)

        # NOT NULL columns ignore explicit nulls (cap_strategy included); description, ai_service_id and
        # max_facts may be cleared (a null max_facts turns the cap off).
        for field, value in changes.items():
            if value is not None or field in ('description', 'ai_service_id', 'max_facts'):
                setattr(memory, field, value)
        try:
            if lost_write:  # same transaction as the change, bounded like the unlink purge
                set_local_timeouts(db, 2000, 5000)
                MemoryRepository.delete_pending_for_inheriting_links(db, memory_id)
            MemoryRepository.update(db, memory)
            return MemoryService._detail(db, memory)
        except IntegrityError as exc:
            db.rollback()
            if not _is_duplicate_name(exc):
                raise
            raise MemoryConflictError(_DUPLICATE_NAME_MSG) from exc
        except (StaleDataError, ObjectDeletedError):  # deleted by a concurrent request
            db.rollback()
            return None

    # ---- erasure ----

    @staticmethod
    def _purge_in_own_session(memory_id: int, app_id: int, reset_only: bool = False,
                              deadline: Optional[float] = None) -> bool:
        """Purge (or only empty, when ``reset_only``) a memory's silos on a dedicated session.

        Returns:
            False if the memory does not exist in the app.

        Raises:
            MemoryPurgeIncompleteError: at least one silo could not be removed (retryable).
        """
        purge_db = SessionLocal()
        try:
            memory = MemoryRepository.get_by_id_and_app_id(purge_db, memory_id, app_id)
            if memory is None:
                return False
            if reset_only:
                result = MemorySiloService.reset_memory(purge_db, memory, deadline)
            else:
                result = MemorySiloService.delete_memory_silos(purge_db, memory, deadline)
        except SQLAlchemyError as exc:
            purge_db.rollback()
            logger.error("memory purge db error memory_id=%s error=%s", memory_id, type(exc).__name__)
            raise MemoryPurgeIncompleteError([]) from exc
        finally:
            purge_db.close()
        if not result.complete:
            raise MemoryPurgeIncompleteError(result.failed_ids)
        return True

    @staticmethod
    def reset_memory(app_id: int, memory_id: int) -> bool:
        """Empty every silo of a memory (all users/keys); the memory and its agent links stay.

        Buffered turns are untouched: neither pending turns nor context rows (already processed, never extracted
        again). Blocking: run off the event loop.

        Returns:
            False if the memory does not exist in the app.

        Raises:
            MemoryPurgeIncompleteError: purge incomplete (retryable).
        """
        return MemoryService._purge_in_own_session(memory_id, app_id, reset_only=True)

    @staticmethod
    def delete_memory(db: Session, app_id: int, memory_id: int, deadline: Optional[float] = None) -> bool:
        """Delete a memory: unlink agents, purge silos/collections (own session), then delete the row.

        Agent links go first (committed) so no new turn can resolve the memory while purging. If the purge is
        incomplete the memory row is kept, its agent links are ALREADY detached and its pending turns dropped, and
        the delete must be retried.
        Blocking: run off the event loop.

        Returns:
            False if the memory does not exist in the app.

        Raises:
            MemoryPurgeIncompleteError: purge incomplete, or a writer recreated a silo meanwhile (retryable).
        """
        memory = MemoryRepository.get_by_id_and_app_id(db, memory_id, app_id)
        if memory is None:
            return False
        MemoryRepository.delete_agent_associations_for_memory(db, memory_id)
        MemoryRepository.delete_pending_turns_for_memory(db, memory_id)
        db.commit()  # also leaves the request session without pending work

        MemoryService._purge_in_own_session(memory_id, app_id, deadline=deadline)

        try:
            db.expire_all()
            memory = MemoryRepository.get_by_id_and_app_id(db, memory_id, app_id)
            if memory is not None:
                MemoryRepository.delete_bounded(db, memory)
        except OperationalError as exc:
            db.rollback()
            if _pg_code(exc) not in _RETRYABLE_SQLSTATES:
                raise
            logger.warning("memory delete timed out memory_id=%s code=%s", memory_id, _pg_code(exc))
            raise MemoryPurgeIncompleteError([]) from exc
        except IntegrityError as exc:  # a silo was created after the purge's last re-list (FK NO ACTION)
            db.rollback()
            logger.error("memory delete blocked by late silo memory_id=%s", memory_id)
            raise MemoryPurgeIncompleteError([]) from exc
        return True

    @staticmethod
    def delete_memories_for_app(db: Session, app_id: int, deadline: Optional[float] = None) -> None:
        """Delete every memory of an app (``AppService.delete_app`` step 1c, before the generic silo sweep).

        ``deadline`` (``time.monotonic()`` value) is the whole request's purge budget: once past it the remaining
        memories are not attempted. Continues through the memories, then raises once. Blocking: run off the loop.

        Raises:
            MemoryPurgeIncompleteError: any memory failed or was skipped (deleted ones stay deleted; retry is safe).
        """
        failed: List[int] = []
        for memory_id in [m.memory_id for m in MemoryRepository.get_all_by_app_id(db, app_id)]:
            if deadline is not None and time.monotonic() >= deadline:
                break
            try:
                MemoryService.delete_memory(db, app_id, memory_id, deadline)
            except MemoryPurgeIncompleteError as exc:
                failed.extend(exc.failed_ids)
        if failed or MemoryRepository.get_all_by_app_id(db, app_id):
            raise MemoryPurgeIncompleteError(failed)

    @staticmethod
    def purge_user_silos(user_id: int, *, app_id: Optional[int], deadline: Optional[float] = None) -> None:
        """Purge a user's user-scope silos on a dedicated session (call before deleting the user / membership).

        ``app_id=None`` spans every App (user deletion only); member removal MUST pass the App.
        Blocking: run off the event loop.

        Raises:
            MemoryPurgeIncompleteError: any silo could not be removed (the user / membership must NOT be deleted).
        """
        purge_db = SessionLocal()
        try:
            result = MemorySiloService.delete_user_silos(purge_db, user_id, app_id, deadline)
        except SQLAlchemyError as exc:
            purge_db.rollback()
            logger.error("memory user purge db error user_id=%s error=%s", user_id, type(exc).__name__)
            raise MemoryPurgeIncompleteError([]) from exc
        finally:
            purge_db.close()
        if not result.complete:
            raise MemoryPurgeIncompleteError(result.failed_ids)

    @staticmethod
    def assert_embedding_service_unused(db: Session, embedding_service_id: int) -> None:
        """Block deleting an embedding service still referenced by a Memory (it fixes the vector dimensions).

        Raises:
            MemoryConflictError: a Memory uses the service.
        """
        if MemoryRepository.exists_with_embedding_service(db, embedding_service_id):
            raise MemoryConflictError("Embedding service is used by one or more memories")
