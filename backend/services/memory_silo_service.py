"""Memory silo materialisation: key resolution, race-safe get-or-create, purge and reset.

All functions are synchronous (DB + vector store I/O); async callers must wrap them in ``asyncio.to_thread``
with a thread-owned session. Memory silos are hidden from generic silo paths, so every call here goes through
``MemoryRepository``. Writers that must not race a purge take the shared per-silo advisory lock
(``MemoryRepository.lock_silo_shared``).

Callers that delete a parent row (Memory / User) after purging MUST also map a foreign-key ``IntegrityError`` on
that delete to ``MemoryPurgeIncompleteError``: a writer can still create a silo between the final re-list of a
purge and the parent delete (``Silo.memory_id`` / ``Silo.user_id`` are NO ACTION FKs); the operation is retryable.
"""
import hashlib
import re
import time
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, List, NamedTuple, Optional

from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session

from db.database import SessionLocal
from models.memory import Memory, MemoryScope
from models.silo import Silo, SiloType
from repositories.memory_repository import MemoryRepository
from services.silo_service import COLLECTION_PREFIX, _get_vector_store
from tools.memory.settings import PURGE_TIME_BUDGET_S
from utils.logger import get_logger

logger = get_logger(__name__)

EXTERNAL_ID_MAX_LEN = 255
_SILO_NAME_MAX_LEN = 255
_HASH_RE = re.compile(r'[0-9a-f]{64}')
_FORBIDDEN_CATEGORIES = ('Cc', 'Cf', 'Cs', 'Zl', 'Zp')
_LOCK_WAIT_MAX_MS = 5000
_STATEMENT_MAX_MS = 15000


class SiloKey(NamedTuple):
    """Resolved silo key: kind is 'u' (user), 'e' (external id, sha256 hex) or 'o' (open)."""
    kind: str
    user_id: Optional[int]
    external_id: Optional[str]


@dataclass
class PurgeResult:
    """Outcome of a purge: complete is False when any silo could not be fully removed."""
    failed_ids: List[int] = field(default_factory=list)
    purged_ids: List[int] = field(default_factory=list)

    @property
    def complete(self) -> bool:
        return not self.failed_ids


def hash_external_id(value: object) -> Optional[str]:
    """Validate an API-supplied external id and return its sha256 hex (the plain value is never stored).

    Stripped and NFC-normalised; empty after strip -> ``None`` (same as absent). Max 255 chars, no control,
    format, surrogate or line/paragraph-separator characters.

    Raises:
        ValueError: not a string or violates the rules (message never contains the value).
    """
    if not isinstance(value, str):
        raise ValueError("external id must be a string")
    value = value.strip()
    if not value:
        return None
    if len(value) > EXTERNAL_ID_MAX_LEN:
        raise ValueError(f"external id must be at most {EXTERNAL_ID_MAX_LEN} characters")
    if any(unicodedata.category(c) in _FORBIDDEN_CATEGORIES for c in value):
        raise ValueError("external id contains invalid characters")
    try:
        return hashlib.sha256(unicodedata.normalize('NFC', value).encode()).hexdigest()
    except (UnicodeError, ValueError):
        raise ValueError("external id contains invalid characters") from None


def _is_not_found(exc: BaseException) -> bool:
    """Qdrant answers 404 (UnexpectedResponse.status_code) when the collection is already gone."""
    if getattr(exc, 'status_code', None) == 404:
        return True
    code = getattr(exc, 'code', None)  # gRPC: grpc.StatusCode.NOT_FOUND
    return callable(code) and getattr(code(), 'name', None) == 'NOT_FOUND'


def _invalidate_cache(silo_id: int) -> None:
    try:
        from services.metadata_values_cache_service import MetadataValuesCacheService  # noqa: PLC0415
        MetadataValuesCacheService.invalidate(silo_id)
    except Exception as exc:
        logger.warning("metadata_values_cache invalidation failed for memory silo=%d: %s", silo_id, exc)


class _SiloSnapshot(NamedTuple):
    """Plain values needed to drop a collection without touching a live session."""
    silo_id: int
    vector_db_type: Optional[str]
    embedding_service: object  # detached EmbeddingService (columns loaded), or None


class MemorySiloService:
    """Resolves and manages the silos materialising a Memory."""

    @staticmethod
    def resolve_silo_key(memory: Memory, user_id: Optional[int] = None,
                         external_id_hash: Optional[str] = None) -> Optional[SiloKey]:
        """A present external-id hash wins regardless of scope; user scope needs an int user_id; open needs none.

        The caller (turn resolver) decides which of ``user_id`` / ``external_id_hash`` to pass.

        Returns:
            None when the memory cannot be keyed (user scope without a user and without external id).

        Raises:
            ValueError: ``external_id_hash`` is not a sha256 hex digest (plaintext can never be persisted).
        """
        if external_id_hash:
            if not isinstance(external_id_hash, str) or not _HASH_RE.fullmatch(external_id_hash):
                raise ValueError("external id hash must be 64 lowercase hex characters")
            return SiloKey('e', None, external_id_hash)
        if memory.scope == MemoryScope.USER.value:
            if isinstance(user_id, int) and not isinstance(user_id, bool):
                return SiloKey('u', user_id, None)
            return None
        return SiloKey('o', None, None)

    @staticmethod
    def get_silo_for_key(db: Session, memory_id: int, app_id: int, key: SiloKey) -> Optional[Silo]:
        """Read-only lookup of the materialised silo for a key (never creates), filtered by memory_id AND app_id."""
        return MemoryRepository.get_silo(db, memory_id, app_id, key.user_id, key.external_id)

    @staticmethod
    def _read_silo(db: Session, memory_id: int, app_id: int, key: SiloKey) -> Optional[Silo]:
        """Lookup through the caller's session; a failure there leaves the caller's session usable."""
        try:
            return MemorySiloService.get_silo_for_key(db, memory_id, app_id, key)
        except SQLAlchemyError:
            db.rollback()
            raise

    @staticmethod
    def get_or_create_silo(db: Session, memory: Memory, key: SiloKey) -> Optional[Silo]:
        """Return the silo for ``key``, creating it race-safely (INSERT .. ON CONFLICT DO NOTHING).

        The caller's ``db`` is only read from (never committed or expired): the insert runs in its own
        short-lived session. Never goes through ``SiloService.create_or_update_silo`` and never touches the
        tier silo quota. Always filtered/created with ``app_id = memory.app_id`` (NFR-1).

        Returns:
            The Silo, or ``None`` if it was purged concurrently right after creation (caller skips this turn).
        """
        memory_id, app_id = memory.memory_id, memory.app_id
        silo = MemorySiloService._read_silo(db, memory_id, app_id, key)
        if silo is not None:
            return silo
        suffix = key.external_id[:16] if key.kind == 'e' else (str(key.user_id) if key.kind == 'u' else 'o')
        values = {
            'name': f"memory_{memory_id}_{key.kind}_{suffix}"[:_SILO_NAME_MAX_LEN],
            'description': memory.description,
            'app_id': app_id,
            'silo_type': SiloType.MEMORY.value,
            'memory_id': memory_id,
            'user_id': key.user_id,
            'external_id': key.external_id,
            'embedding_service_id': memory.embedding_service_id,
            'vector_db_type': memory.vector_db_type,
            'create_date': datetime.now(),
            'fixed_metadata': False,
            'is_frozen': False,
        }
        writer = SessionLocal()
        try:
            # Bounded lock/statement waits (e.g. a concurrent purge holding the key): never hang a turn.
            MemoryRepository.insert_silo_if_absent(writer, values, lock_timeout_ms=2000, statement_timeout_ms=5000)
        except Exception:
            writer.rollback()  # the writer's own session only; the caller's db is untouched
            raise
        finally:
            writer.close()
        # Loser of a race inserted nothing; either way the row now exists (READ COMMITTED).
        return MemorySiloService._read_silo(db, memory_id, app_id, key)

    @staticmethod
    def _snapshot(db: Session, silos: List[Silo]) -> List[_SiloSnapshot]:
        """Capture plain values, detach embedding services, and end the read transaction before any vector I/O."""
        snaps = []
        for silo in silos:
            es = silo.embedding_service
            if es is not None and es in db:  # silos of one memory share a single eager-loaded object
                db.expunge(es)
            snaps.append(_SiloSnapshot(silo.silo_id, silo.vector_db_type, es))
        db.rollback()
        return snaps

    @staticmethod
    def _drop_collection(db: Session, snap: _SiloSnapshot) -> None:
        """Delete the silo's collection. Errors propagate (no silent leak); an already-missing one is a success.

        PGVector goes through plain SQL inside the caller's locked transaction (no embeddings client is built, so an
        unbuildable embedding config can never block a purge). Qdrant is deleted unconditionally (fail closed on transport errors).
        ponytail: the Qdrant store API takes no per-call timeout; the client's own timeout bounds each call.
        """
        if (snap.vector_db_type or '').strip().upper() == 'QDRANT':
            store = _get_vector_store(vector_db_type=snap.vector_db_type)
            name = COLLECTION_PREFIX + str(snap.silo_id)
            # No collection_exists pre-check: the store swallows transport errors there and would report
            # "missing" during an outage. Only a confirmed not-found (404 / gRPC NOT_FOUND) is success.
            try:
                store.delete_collection(name, snap.embedding_service)
            except Exception as exc:
                if not _is_not_found(exc):
                    raise
        else:
            MemoryRepository.drop_pgvector_collection(db, snap.silo_id)
        _invalidate_cache(snap.silo_id)

    @staticmethod
    def _drop_locked(db: Session, snap: _SiloSnapshot, delete_row: bool, deadline: float) -> None:
        """Under the per-silo advisory lock: re-check the row, drop the collection, optionally delete the row.

        The lock wait and the statements under it are bounded by the remaining purge budget; a lock timeout
        raises (the caller lists the silo as failed: row kept, retryable).
        """
        remaining_ms = int((deadline - time.monotonic()) * 1000)
        if remaining_ms <= 0:
            raise TimeoutError("memory purge budget exhausted")
        MemoryRepository.lock_silo(db, snap.silo_id, max(1, min(remaining_ms, _LOCK_WAIT_MAX_MS)),
                                   max(1, min(remaining_ms, _STATEMENT_MAX_MS)))
        if not MemoryRepository.silo_exists(db, snap.silo_id):
            db.rollback()  # already purged by someone else: success
            return
        MemorySiloService._drop_collection(db, snap)
        if time.monotonic() >= deadline:  # over budget: keep the row, report failed (retryable)
            raise TimeoutError("memory purge budget exhausted")
        if delete_row:
            MemoryRepository.delete_silo_row(db, snap.silo_id)
        db.commit()

    @staticmethod
    def _run(db: Session, silos: List[Silo], delete_row: bool,
             relist: Optional[Callable[[Session], List[Silo]]] = None,
             deadline: Optional[float] = None) -> PurgeResult:
        """Process ``silos`` within the time budget; with ``relist`` also sweep silos created meanwhile.

        A writer may create a silo after the snapshot was taken; after each pass ``relist`` is queried again and
        unseen silos are processed too (repeat while budget remains; over budget they land in ``failed_ids``).
        """
        result = PurgeResult()
        deadline = deadline if deadline is not None else time.monotonic() + PURGE_TIME_BUDGET_S
        seen: set = set()
        batch = silos
        while batch:
            batch_ids = [s.silo_id for s in batch]  # plain ints before any rollback can expire the ORM objects
            try:
                snaps = MemorySiloService._snapshot(db, batch)
            except Exception:
                db.rollback()
                logger.error("memory silo snapshot failed", exc_info=True)
                result.failed_ids.extend(batch_ids)
                return result
            seen.update(batch_ids)
            for snap in snaps:
                try:
                    MemorySiloService._drop_locked(db, snap, delete_row, deadline)
                    result.purged_ids.append(snap.silo_id)
                except Exception:
                    db.rollback()
                    logger.error("memory silo %s failed silo_id=%s", "purge" if delete_row else "reset",
                                 snap.silo_id, exc_info=True)
                    result.failed_ids.append(snap.silo_id)
            batch = [s for s in relist(db) if s.silo_id not in seen] if relist and time.monotonic() < deadline else []
        return result

    @staticmethod
    def purge_silos(db: Session, silos: List[Silo],
                    relist: Optional[Callable[[Session], List[Silo]]] = None,
                    deadline: Optional[float] = None) -> PurgeResult:
        """Delete each silo's collection, then its DB row, one silo per transaction.

        Takes the exclusive per-silo advisory lock (bounded by the remaining ``PURGE_TIME_BUDGET_S``) and
        re-checks the row. A silo whose collection deletion or lock fails keeps its row (retryable) and is listed
        in ``failed_ids``. A never-written silo (no collection) is a success. ``relist`` (optional) re-queries the
        owner's silos after each pass to catch silos created meanwhile.

        Session contract: ``db`` MUST be a dedicated session with no pending work (it is rolled back and
        committed once per silo); never pass the request session.
        """
        return MemorySiloService._run(db, silos, delete_row=True, relist=relist, deadline=deadline)

    @staticmethod
    def reset_memory(db: Session, memory: Memory, deadline: Optional[float] = None) -> PurgeResult:
        """Empty every silo of a memory (drop collections, keep rows; recreated lazily on write).

        Session contract: ``db`` MUST be a dedicated session with no pending work (it is rolled back and
        committed once per silo); never pass the request session.
        """
        memory_id, app_id = memory.memory_id, memory.app_id
        silos = MemoryRepository.list_silos_for_memory(db, memory_id, app_id)
        return MemorySiloService._run(db, silos, delete_row=False, deadline=deadline)

    @staticmethod
    def delete_memory_silos(db: Session, memory: Memory, deadline: Optional[float] = None) -> PurgeResult:
        """Purge every silo of a memory (re-listing after each pass to catch concurrent creations).

        Session contract: ``db`` MUST be a dedicated session with no pending work (it is rolled back and
        committed once per silo); never pass the request session.
        """
        memory_id, app_id = memory.memory_id, memory.app_id  # plain values: the ORM object may expire/vanish

        def relist(session: Session) -> List[Silo]:
            return MemoryRepository.list_silos_for_memory(session, memory_id, app_id)

        return MemorySiloService.purge_silos(db, relist(db), relist=relist, deadline=deadline)

    @staticmethod
    def delete_user_silos(db: Session, user_id: int, app_id: Optional[int] = None,
                          deadline: Optional[float] = None) -> PurgeResult:
        """Purge a user's user-scope silos (all apps, or one when ``app_id`` is given); call before deleting the user.

        Session contract: ``db`` MUST be a dedicated session with no pending work (it is rolled back and
        committed once per silo); never pass the request session.
        """
        def relist(session: Session) -> List[Silo]:
            return MemoryRepository.list_silos_for_user(session, user_id, app_id)

        return MemorySiloService.purge_silos(db, relist(db), relist=relist, deadline=deadline)
