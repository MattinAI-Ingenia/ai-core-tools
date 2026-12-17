from typing import Dict, List, Optional, Tuple

from sqlalchemy import (
    Integer, Numeric, Text, and_, case, cast, column, delete, func, literal, select, table, text, update,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, aliased, joinedload, selectinload

from models.agent import Agent
from models.conversation import Conversation
from models.memory import AgentMemory, Memory, MemoryPendingTurn
from models.silo import Silo
from repositories.internal_chat_repository import set_local_timeouts
from tools.memory.fact_cap import DEFAULT_SCORE
from tools.memory.settings import WRITE_ACCESS


# Namespace (first int4 key) of the per-silo advisory lock shared by purge/reset and the memory writer.
MEMORY_SILO_LOCK_NS = 0x4D454D53
# Namespace of the per-silo advisory lock of the fact cap: EXCLUSIVE for writers that insert into a capped memory,
# SHARED for inserting writers without a cap and for manual fact edits/deletes. Separate from MEMORY_SILO_LOCK_NS:
# upgrading that shared lock to exclusive would deadlock two writers holding it.
MEMORY_CAP_LOCK_NS = 0x4D454D43  # "MEMC"

# k nearest facts of a PGVector collection for several precomputed vectors, in ONE statement. MATERIALIZED makes the
# collection's rows be scanned once even though the LATERAL runs per vector: the WHERE rides the collection_id B-tree
# index (migration pgvidx001; PGVectorStore._ensure_collection_index on a fresh install). Tables and columns must stay
# in sync with tools/vector_stores/pgvector_store.py (as _pgvector_tables). The outer sort is on (i, d): ties on i
# alone have no guaranteed order. ponytail: the exact scan still reads every row of the collection per statement -
# fine for memory silos; an HNSW index is not possible (the embedding column has no fixed dimension, models differ
# per silo).
_PG_KNN_SQL = text("""
WITH f AS MATERIALIZED (
  SELECT e.id, e.document, e.cmetadata, e.embedding
  FROM langchain_pg_embedding e
  WHERE e.collection_id = (SELECT c.uuid FROM langchain_pg_collection c WHERE c.name = :name))
SELECT q.i, n.id, n.document, n.cmetadata
FROM unnest(CAST(:vecs AS text[])) WITH ORDINALITY AS q(v, i)
CROSS JOIN LATERAL (
  SELECT f.id, f.document, f.cmetadata, f.embedding <=> CAST(q.v AS vector) AS d
  FROM f ORDER BY d LIMIT :k) n
ORDER BY q.i, n.d
""")


def _pg_collection_name(silo_id: int) -> str:
    """PGVector collection of a silo (keep in sync with ``COLLECTION_PREFIX`` in services/silo_service.py)."""
    return f"silo_{int(silo_id)}"


def _lease_key(conversation_id: int, memory_id: int) -> int:
    """bigint advisory key of the extraction lease of one (conversation, memory).

    Advisory keys share one namespace per database with every other user of ``pg_advisory_lock(bigint)``; this
    one only overlaps the fixed single-key locks of langchain_postgres (e.g. its collection/table creation lock)
    if ``conversation_id << 31 | memory_id`` equals that constant, which needs a conversation id in the billions.
    The two-int ``MEMORY_SILO_LOCK_NS`` locks live in a separate key space."""
    return (int(conversation_id) << 31) | int(memory_id)


class MemoryRepository:
    """Data access for Memory and AgentMemory. Every Memory lookup is app-scoped."""

    @staticmethod
    def get_all_by_app_id(db: Session, app_id: int) -> List[Memory]:
        """List an app's memories ordered by name."""
        if app_id is None:
            raise ValueError("app_id is required")
        return db.query(Memory).filter(Memory.app_id == app_id).order_by(Memory.name, Memory.memory_id).all()

    @staticmethod
    def get_by_id_and_app_id(db: Session, memory_id: int, app_id: int) -> Optional[Memory]:
        """Get a memory by ID, scoped to its app."""
        if app_id is None:
            raise ValueError("app_id is required")
        return db.query(Memory).filter(Memory.memory_id == memory_id, Memory.app_id == app_id).first()

    @staticmethod
    def get_by_name_and_app_id(db: Session, name: str, app_id: int) -> Optional[Memory]:
        """Get a memory by case-insensitive name (matches the uq_memory_app_lower_name index)."""
        if app_id is None:
            raise ValueError("app_id is required")
        return db.query(Memory).filter(
            func.lower(Memory.name) == name.lower(), Memory.app_id == app_id
        ).first()

    @staticmethod
    def get_ids_by_lower_names(db: Session, app_id: int, lower_names: List[str]) -> Dict[str, int]:
        """Map lower-cased name -> memory_id for the app's memories matching ``lower_names`` (one query)."""
        if app_id is None:
            raise ValueError("app_id is required")
        if not lower_names:
            return {}
        rows = db.execute(
            select(func.lower(Memory.name), Memory.memory_id).where(
                Memory.app_id == app_id, func.lower(Memory.name).in_(lower_names)
            )
        ).all()
        return {name: memory_id for name, memory_id in rows}

    @staticmethod
    def get_link_defaults_in_app(db: Session, memory_ids: set,
                                 app_id: int) -> Dict[int, Tuple[Optional[str], str]]:
        """``{memory_id: (description, default_access)}`` for the subset of memory_ids that belong to the app."""
        if not memory_ids:
            return {}
        rows = db.query(Memory.memory_id, Memory.description, Memory.default_access).filter(
            Memory.memory_id.in_(memory_ids), Memory.app_id == app_id).all()
        return {memory_id: (description, default_access) for memory_id, description, default_access in rows}

    @staticmethod
    def list_link_access_without_override(db: Session, memory_id: int) -> List[Optional[str]]:
        """``access`` of every agent link to the memory with a blank description (it relies on the memory's)."""
        rows = db.query(AgentMemory.access).filter(
            AgentMemory.memory_id == memory_id,
            func.coalesce(func.trim(AgentMemory.description), '') == '').all()
        return [access for (access,) in rows]

    @staticmethod
    def create(db: Session, memory: Memory) -> Memory:
        """Create a memory."""
        db.add(memory)
        db.commit()
        db.refresh(memory)
        return memory

    @staticmethod
    def update(db: Session, memory: Memory) -> Memory:
        """Update a memory."""
        db.add(memory)
        db.commit()
        db.refresh(memory)
        return memory

    @staticmethod
    def delete(db: Session, memory: Memory) -> None:
        """Delete a memory row. Callers must purge its silos first (Silo.memory_id FK is NO ACTION)."""
        db.delete(memory)
        db.commit()

    @staticmethod
    def exists_with_embedding_service(db: Session, embedding_service_id: int) -> bool:
        """True if any Memory (any app) uses the embedding service."""
        return db.query(Memory.memory_id).filter(
            Memory.embedding_service_id == embedding_service_id).first() is not None

    # ---- agent associations ----

    @staticmethod
    def get_agent_associations(db: Session, agent_id: int) -> List[AgentMemory]:
        """List an agent's memory associations."""
        return db.query(AgentMemory).filter(AgentMemory.agent_id == agent_id).all()

    @staticmethod
    def create_agent_association(db: Session, agent_id: int, memory_id: int, description: Optional[str] = None,
                                 recall_k: Optional[int] = None,
                                 write_every_n_turns: Optional[int] = None,
                                 access: Optional[str] = None) -> AgentMemory:
        """Add an agent-memory association (no commit). ``recall_k`` / ``write_every_n_turns`` / ``access``:
        None = inherit."""
        assoc = AgentMemory(agent_id=agent_id, memory_id=memory_id, description=description,
                            recall_k=recall_k, write_every_n_turns=write_every_n_turns, access=access)
        db.add(assoc)
        return assoc

    @staticmethod
    def delete_agent_association(db: Session, association: AgentMemory) -> None:
        """Delete an agent-memory association (no commit)."""
        db.delete(association)

    @staticmethod
    def delete_agent_associations_for_memory(db: Session, memory_id: int) -> None:
        """Bulk-delete every agent link of a memory (no commit): stops new recall/write resolution."""
        db.query(AgentMemory).filter(AgentMemory.memory_id == memory_id).delete(synchronize_session=False)

    # ---- memory silos (silo_type MEMORY; the only code allowed to see them) ----

    @staticmethod
    def _silo_key_clause(user_id: Optional[int], external_id: Optional[str]):
        """Filter matching exactly one silo key (user / external / open); mirrors the partial unique indexes."""
        if user_id is not None:
            return Silo.user_id == user_id
        if external_id is not None:
            return Silo.external_id == external_id
        return and_(Silo.user_id.is_(None), Silo.external_id.is_(None))

    @staticmethod
    def get_silo(db: Session, memory_id: int, app_id: int,
                 user_id: Optional[int], external_id: Optional[str]) -> Optional[Silo]:
        """Get the materialised silo for a key, filtered by memory_id AND app_id (NFR-1)."""
        return db.query(Silo).options(joinedload(Silo.embedding_service)).filter(
            Silo.memory_id == memory_id, Silo.app_id == app_id,
            MemoryRepository._silo_key_clause(user_id, external_id),
        ).first()

    @staticmethod
    def insert_silo_if_absent(db: Session, values: dict, lock_timeout_ms: int = 2000,
                              statement_timeout_ms: int = 5000) -> None:
        """INSERT ... ON CONFLICT DO NOTHING against the partial unique index of the silo key, then commit.

        Commits the given session: pass a short-lived one, never a caller-owned session.
        """
        set_local_timeouts(db, lock_timeout_ms, statement_timeout_ms)  # transaction-local: never leaks
        stmt = pg_insert(Silo).values(**values)
        if values.get('user_id') is not None:
            stmt = stmt.on_conflict_do_nothing(
                index_elements=['memory_id', 'user_id'], index_where=text('user_id IS NOT NULL'))
        elif values.get('external_id') is not None:
            stmt = stmt.on_conflict_do_nothing(
                index_elements=['memory_id', 'external_id'], index_where=text('external_id IS NOT NULL'))
        else:
            stmt = stmt.on_conflict_do_nothing(
                index_elements=['memory_id'],
                index_where=text('memory_id IS NOT NULL AND user_id IS NULL AND external_id IS NULL'))
        db.execute(stmt)
        db.commit()

    @staticmethod
    def count_silos_for_app(db: Session, app_id: int) -> int:
        """Number of memory silos left in an app (delete_app leftover check)."""
        # Filter through Memory so ix_silo_memory_id is used (Silo.app_id is not indexed).
        return db.query(func.count(Silo.silo_id)).filter(
            Silo.memory_id.in_(select(Memory.memory_id).where(Memory.app_id == app_id))).scalar() or 0

    @staticmethod
    def count_silos_for_memory(db: Session, memory_id: int, app_id: int) -> int:
        """Silo count of one memory (uses ix_silo_memory_id)."""
        return db.query(func.count(Silo.silo_id)).filter(
            Silo.memory_id == memory_id, Silo.app_id == app_id).scalar() or 0

    @staticmethod
    def delete_pending_turns_for_memory(db: Session, memory_id: int) -> None:
        """Bulk-delete the buffered turns of a memory (no commit): no extraction can recreate its silos."""
        db.query(MemoryPendingTurn).filter(MemoryPendingTurn.memory_id == memory_id).delete(
            synchronize_session=False)

    @staticmethod
    def delete_pending_turns_for_user(db: Session, user_id: int) -> None:
        """Bulk-delete the buffered turns in conversations a user owns (no commit).

        Needed because ``Conversation.user_id`` is ON DELETE SET NULL (those rows would survive the user); rows keyed
        by ``silo_user_id`` go with the user through the FK's ON DELETE CASCADE.
        """
        db.query(MemoryPendingTurn).filter(MemoryPendingTurn.conversation_id.in_(
            select(Conversation.conversation_id).where(Conversation.user_id == user_id)
        )).delete(synchronize_session=False)

    @staticmethod
    def delete_pending_turns_for_user_in_app(db: Session, user_id: int, app_id: int) -> None:
        """Bulk-delete a user's buffered turns in conversations of one app's agents (no commit; member removal)."""
        db.query(MemoryPendingTurn).filter(MemoryPendingTurn.conversation_id.in_(
            select(Conversation.conversation_id).join(Agent, Agent.agent_id == Conversation.agent_id)
            .where(Conversation.user_id == user_id, Agent.app_id == app_id)
        )).delete(synchronize_session=False)

    @staticmethod
    def count_silos_for_user(db: Session, user_id: int, app_id: Optional[int] = None) -> int:
        """Memory silos still keyed to a user (all apps, or one when ``app_id`` is given; leftover checks)."""
        query = db.query(func.count(Silo.silo_id)).filter(Silo.user_id == user_id, Silo.memory_id.isnot(None))
        if app_id is not None:
            query = query.filter(Silo.app_id == app_id)
        return query.scalar() or 0

    @staticmethod
    def delete_bounded(db: Session, memory: Memory, lock_timeout_ms: int = 5000,
                       statement_timeout_ms: int = 15000) -> None:
        """Delete a memory row with bounded lock wait / statement time, then commit."""
        set_local_timeouts(db, lock_timeout_ms, statement_timeout_ms)
        db.delete(memory)
        db.commit()

    @staticmethod
    def count_agents_by_memory(db: Session, app_id: int) -> Dict[int, int]:
        """Number of agents linked to each memory of an app (one grouped query)."""
        rows = db.query(AgentMemory.memory_id, func.count(AgentMemory.agent_id)).filter(
            AgentMemory.memory_id.in_(select(Memory.memory_id).where(Memory.app_id == app_id)),
            AgentMemory.agent_id.in_(select(Agent.agent_id).where(Agent.visible_clause()))
        ).group_by(AgentMemory.memory_id).all()
        return {memory_id: n for memory_id, n in rows}

    @staticmethod
    def list_agents_for_memory(db: Session, memory_id: int, app_id: int) -> List[Tuple[int, str, Optional[str]]]:
        """``(agent_id, name, access)`` of the app's agents linked to a memory (one join); ``access`` is the
        link's own value (None = inherits the memory's)."""
        rows = db.query(Agent.agent_id, Agent.name, AgentMemory.access).join(AgentMemory, AgentMemory.agent_id == Agent.agent_id).filter(
            AgentMemory.memory_id == memory_id, Agent.app_id == app_id, Agent.visible_clause()).order_by(Agent.name, Agent.agent_id).all()
        return [(agent_id, name, access) for agent_id, name, access in rows]

    @staticmethod
    def count_silos_by_memory(db: Session, app_id: int) -> Dict[int, int]:
        """Silo count per memory of an app (one grouped query)."""
        rows = db.query(Silo.memory_id, func.count(Silo.silo_id)).filter(
            Silo.memory_id.in_(select(Memory.memory_id).where(Memory.app_id == app_id))
        ).group_by(Silo.memory_id).all()
        return {memory_id: n for memory_id, n in rows}

    @staticmethod
    def list_silos_for_memory(db: Session, memory_id: int, app_id: int) -> List[Silo]:
        """All silos of a memory, filtered by memory_id AND app_id (NFR-1)."""
        return db.query(Silo).options(selectinload(Silo.embedding_service)).filter(
            Silo.memory_id == memory_id, Silo.app_id == app_id).order_by(Silo.silo_id).all()

    @staticmethod
    def list_silos_for_user(db: Session, user_id: int, app_id: Optional[int] = None) -> List[Silo]:
        """User-scope silos of a user across apps (or of one app when ``app_id`` is given)."""
        query = db.query(Silo).options(selectinload(Silo.embedding_service)).filter(
            Silo.user_id == user_id, Silo.memory_id.isnot(None))
        if app_id is not None:
            query = query.filter(Silo.app_id == app_id)
        return query.order_by(Silo.silo_id).all()

    @staticmethod
    def lock_silo(db: Session, silo_id: int, lock_timeout_ms: int = 5000, statement_timeout_ms: int = 15000) -> None:
        """Take the transaction-scoped EXCLUSIVE advisory lock of a memory silo (released on commit/rollback).

        Bounded by transaction-local lock/statement timeouts (the statement one also covers the work done under
        the lock): a writer holding the shared lock raises a lock timeout instead of stalling the purge.
        """
        set_local_timeouts(db, lock_timeout_ms, statement_timeout_ms)
        db.execute(select(func.pg_advisory_xact_lock(MEMORY_SILO_LOCK_NS, silo_id)))

    @staticmethod
    def lock_silo_shared(db: Session, silo_id: int, timeout_ms: int) -> None:
        """Take the transaction-scoped SHARED advisory lock of a memory silo (writers; purge/reset take it exclusive).

        Bounded by a transaction-local ``lock_timeout`` so a purge in flight can never stall a turn indefinitely.
        """
        db.execute(select(func.set_config("lock_timeout", str(int(timeout_ms)), True)))
        db.execute(select(func.pg_advisory_xact_lock_shared(MEMORY_SILO_LOCK_NS, silo_id)))

    @staticmethod
    def drop_pgvector_collection(db: Session, silo_id: int) -> None:
        """Delete the PGVector collection ``silo_<id>`` (embeddings, then collection row) without building a store.

        Keep in sync with tools/vector_stores/pgvector_store.py (langchain_pg_* schema).

        No commit. A never-written silo (no collection, or the langchain tables not created yet) is a no-op.
        """
        tables = MemoryRepository._pgvector_tables(db)
        if tables is None:
            return
        coll, emb = tables
        name = _pg_collection_name(silo_id)
        db.execute(delete(emb).where(emb.c.collection_id.in_(select(coll.c.uuid).where(coll.c.name == name))))
        db.execute(delete(coll).where(coll.c.name == name))

    @staticmethod
    def _pgvector_tables(db: Session):
        """``(collection, embedding)`` Core tables, or ``None`` while the langchain tables do not exist yet.

        Keep in sync with tools/vector_stores/pgvector_store.py (langchain_pg_* schema).
        """
        if db.execute(select(func.to_regclass("langchain_pg_collection"))).scalar() is None:
            return None
        if db.execute(select(func.to_regclass("langchain_pg_embedding"))).scalar() is None:
            return None
        return (table("langchain_pg_collection", column("uuid"), column("name")),
                table("langchain_pg_embedding", column("id"), column("collection_id"),
                      column("document"), column("cmetadata"), column("embedding")))

    @staticmethod
    def lock_silo_cap(db: Session, silo_id: int, timeout_ms: int, shared: bool = False) -> None:
        """Take the transaction-scoped advisory lock of the fact cap of a memory silo: EXCLUSIVE (a capped write) or
        ``shared`` (an uncapped inserting write, a manual fact edit/delete: they never block each other, only a
        capped write).

        Taken after the shared silo lock (``lock_silo_shared``) and before the first write to the store.
        Bounded by a transaction-local ``lock_timeout``.
        """
        db.execute(select(func.set_config("lock_timeout", str(int(timeout_ms)), True)))
        lock = func.pg_advisory_xact_lock_shared if shared else func.pg_advisory_xact_lock
        db.execute(select(lock(MEMORY_CAP_LOCK_NS, silo_id)))

    @staticmethod
    def _effective_score(md):
        """SQL of ``fact_cap.valid_score`` over a JSONB metadata column: int 1-5, else ``DEFAULT_SCORE``."""
        return case((and_(func.jsonb_typeof(md.op("->")("score")) == "number",
                          md.op("->>")("score").in_(("1", "2", "3", "4", "5"))),
                     cast(md.op("->>")("score"), Integer)), else_=DEFAULT_SCORE)

    @staticmethod
    def _effective_recalls(md):
        """SQL of ``fact_cap.valid_recall_count`` over a JSONB metadata column: int >= 0 (NUMERIC), else 0."""
        return case((and_(func.jsonb_typeof(md.op("->")("recall_count")) == "number",
                          md.op("->>")("recall_count").op("~")("^[0-9]+$")),
                     cast(md.op("->>")("recall_count"), Numeric)), else_=0)

    @staticmethod
    def _pg_scope(db: Session, silo_id: int):
        """``(emb, collection filter)`` of ``silo_<id>``, or ``None`` while the langchain tables do not exist."""
        tables = MemoryRepository._pgvector_tables(db)
        if tables is None:
            return None
        coll, emb = tables
        return emb, emb.c.collection_id.in_(select(coll.c.uuid).where(coll.c.name == _pg_collection_name(silo_id)))

    @staticmethod
    def count_pgvector_facts(db: Session, silo_id: int) -> int:
        """Number of embeddings of collection ``silo_<id>``. No commit."""
        scope = MemoryRepository._pg_scope(db, silo_id)
        if scope is None:
            return 0
        emb, in_coll = scope
        return int(db.execute(select(func.count()).select_from(emb).where(in_coll)).scalar() or 0)

    @staticmethod
    def list_pgvector_facts_for_eviction(db: Session, silo_id: int, strategy: str,
                                         limit: Optional[int] = None) -> List[Tuple[str, Optional[str], int, int]]:
        """``(id, age, effective score, effective recall count)`` of ``silo_<id>``, first to evict first.

        Same order as ``tools.memory.fact_cap.eviction_order`` (``COLLATE "C"``; malformed score / recall_count
        values count as 3 / 0 and never fail the query). Ids and metadata only: no document, no embedding.

        Raises:
            ValueError: unknown ``strategy``.
        """
        scope = MemoryRepository._pg_scope(db, silo_id)
        if scope is None:
            return []
        emb, in_coll = scope
        md = emb.c.cmetadata
        score, recalls = MemoryRepository._effective_score(md), MemoryRepository._effective_recalls(md)
        age = func.coalesce(md.op("->>")("last_seen_at"), md.op("->>")("created_at"))
        age_key = (age.collate("C").asc().nulls_first(), emb.c.id.collate("C"))
        orders = {"oldest": age_key, "least_useful": (score.asc(), *age_key),
                  "least_recalled": (score.asc(), recalls.asc(), *age_key)}
        if strategy not in orders:
            raise ValueError(f"unknown cap strategy: {strategy!r}")
        stmt = select(emb.c.id, age, score, recalls).where(in_coll).order_by(*orders[strategy])
        if limit is not None:
            stmt = stmt.limit(limit)
        return [(r[0], r[1], int(r[2]), int(r[3])) for r in db.execute(stmt).all()]

    @staticmethod
    def touch_pgvector_facts(db: Session, silo_id: int, ids: List[str], seen_at: str) -> int:
        """Set ``cmetadata.last_seen_at`` on existing embeddings ``ids`` of ``silo_<id>``; never inserts. Rowcount."""
        scope = MemoryRepository._pg_scope(db, silo_id)
        if scope is None or not ids:
            return 0
        emb, in_coll = scope
        patch = cast({"last_seen_at": seen_at}, JSONB)  # a dict: JSONB serializes the bound value itself
        result = db.execute(update(emb).where(emb.c.id.in_(ids), in_coll).values(
            cmetadata=func.coalesce(emb.c.cmetadata, cast({}, JSONB)).op("||")(patch)))
        return result.rowcount or 0

    @staticmethod
    def add_pgvector_recalls(db: Session, silo_id: int, ids: List[str]) -> int:
        """Add 1 to ``cmetadata.recall_count`` of existing embeddings ``ids`` of ``silo_<id>`` in one atomic UPDATE.

        Uses the eviction's effective counter (malformed -> 0), keeps the other keys, never inserts, takes no cap
        lock (the row lock suffices). Rowcount; no commit.
        """
        scope = MemoryRepository._pg_scope(db, silo_id)
        if scope is None or not ids:
            return 0
        emb, in_coll = scope
        recalls = MemoryRepository._effective_recalls(emb.c.cmetadata)
        result = db.execute(update(emb).where(
            emb.c.id.in_(ids), in_coll,
            func.jsonb_typeof(func.coalesce(emb.c.cmetadata, cast({}, JSONB))) == "object").values(
            cmetadata=func.jsonb_set(func.coalesce(emb.c.cmetadata, cast({}, JSONB)),
                                     literal(["recall_count"], ARRAY(Text)), func.to_jsonb(recalls + 1))))
        return result.rowcount or 0

    @staticmethod
    def delete_pgvector_facts(db: Session, silo_id: int, ids: List[str]) -> int:
        """Delete embeddings ``ids`` of ``silo_<id>`` in one statement. Rowcount (unknown ids: no-op); no commit."""
        scope = MemoryRepository._pg_scope(db, silo_id)
        if scope is None or not ids:
            return 0
        emb, in_coll = scope
        return db.execute(delete(emb).where(emb.c.id.in_(ids), in_coll)).rowcount or 0

    @staticmethod
    def list_pgvector_facts(db: Session, silo_id: int, limit: int,
                            cursor: Optional[str] = None) -> List[Tuple[str, str, dict]]:
        """``(id, document, cmetadata)`` of collection ``silo_<id>``, ascending id, from ``cursor`` (inclusive).

        Returns up to ``limit + 1`` rows: the extra one is the next page's cursor. Read only, no embeddings client.
        """
        tables = MemoryRepository._pgvector_tables(db)
        if tables is None:
            return []
        set_local_timeouts(db, 2000, 5000)  # 55P03 / 57014 -> OperationalError -> 503 + Retry-After
        coll, emb = tables
        stmt = select(emb.c.id, emb.c.document, emb.c.cmetadata).where(
            emb.c.collection_id.in_(select(coll.c.uuid).where(coll.c.name == _pg_collection_name(silo_id))))
        if cursor is not None:
            stmt = stmt.where(emb.c.id >= cursor)
        rows = db.execute(stmt.order_by(emb.c.id).limit(limit + 1)).all()
        return [(row[0], row[1] or "", row[2] if isinstance(row[2], dict) else {}) for row in rows]

    @staticmethod
    def search_pgvector_facts(db: Session, silo_id: int, vectors: List[List[float]],
                              k: int) -> List[List[Tuple[str, str, dict]]]:
        """Per vector (same order), its ``k`` nearest ``(id, document, cmetadata)`` of ``silo_<id>``, closest first.

        Read only, no embeddings client (vectors are precomputed): one statement per group, meant for the memory
        worker. Vectors travel as a bound parameter. No commit: the caller owns the short transaction.
        """
        tables = MemoryRepository._pgvector_tables(db) if vectors else None
        if tables is None:
            return [[] for _ in vectors]
        set_local_timeouts(db, 2000, 5000)  # 55P03 / 57014 -> OperationalError
        vecs = ["[" + ",".join(str(float(x)) for x in v) + "]" for v in vectors]
        rows = db.execute(_PG_KNN_SQL, {"name": _pg_collection_name(silo_id), "vecs": vecs, "k": int(k)}).all()
        out: List[List[Tuple[str, str, dict]]] = [[] for _ in vectors]
        for r in rows:
            out[int(r[0]) - 1].append((r[1], r[2] or "", r[3] if isinstance(r[3], dict) else {}))
        return out

    @staticmethod
    def delete_pgvector_fact(db: Session, silo_id: int, fact_id: str) -> int:
        """Delete one embedding of collection ``silo_<id>`` by id. Returns the rowcount; no commit."""
        tables = MemoryRepository._pgvector_tables(db)
        if tables is None:
            return 0
        coll, emb = tables
        result = db.execute(delete(emb).where(
            emb.c.id == fact_id,
            emb.c.collection_id.in_(select(coll.c.uuid).where(coll.c.name == _pg_collection_name(silo_id)))))
        return result.rowcount or 0

    @staticmethod
    def get_pgvector_fact(db: Session, silo_id: int,
                          fact_id: str) -> Optional[Tuple[str, str, dict]]:
        """``(id, document, cmetadata)`` of one embedding of collection ``silo_<id>`` (None when missing)."""
        tables = MemoryRepository._pgvector_tables(db)
        if tables is None:
            return None
        set_local_timeouts(db, 2000, 5000)  # 55P03 / 57014 -> OperationalError -> 503 + Retry-After
        coll, emb = tables
        row = db.execute(select(emb.c.id, emb.c.document, emb.c.cmetadata).where(
            emb.c.id == fact_id,
            emb.c.collection_id.in_(select(coll.c.uuid).where(coll.c.name == _pg_collection_name(silo_id))))).first()
        if row is None:
            return None
        return (row[0], row[1] or "", row[2] if isinstance(row[2], dict) else {})

    @staticmethod
    def update_pgvector_fact(db: Session, silo_id: int, fact_id: str, document: str, vector: List[float]) -> int:
        """Replace one embedding's document and vector of collection ``silo_<id>`` (id and metadata kept).

        Returns the rowcount; no commit. The caller holds the silo's shared lock.
        """
        tables = MemoryRepository._pgvector_tables(db)
        if tables is None:
            return 0
        coll, emb = tables
        result = db.execute(update(emb).where(
            emb.c.id == fact_id,
            emb.c.collection_id.in_(select(coll.c.uuid).where(coll.c.name == _pg_collection_name(silo_id)))
        ).values(document=document, embedding=vector))
        return result.rowcount or 0

    @staticmethod
    def get_agent_names(db: Session, app_id: int, agent_ids: List[int]) -> Dict[int, str]:
        """``{agent_id: name}`` of the app's visible agents among ``agent_ids`` (one query)."""
        if not agent_ids:
            return {}
        rows = db.query(Agent.agent_id, Agent.name).filter(
            Agent.agent_id.in_(agent_ids), Agent.app_id == app_id, Agent.visible_clause()).all()
        return {agent_id: name for agent_id, name in rows}

    @staticmethod
    def silo_exists(db: Session, silo_id: int) -> bool:
        """True if the memory silo row still exists."""
        return db.query(Silo.silo_id).filter(Silo.silo_id == silo_id, Silo.memory_id.isnot(None)).first() is not None

    @staticmethod
    def delete_silo_row(db: Session, silo_id: int) -> None:
        """Delete one memory silo row (no commit; the collection must already be gone)."""
        db.query(Silo).filter(Silo.silo_id == silo_id, Silo.memory_id.isnot(None)).delete(synchronize_session=False)

    # ---- agent form / detail reads ----

    @staticmethod
    def list_agent_memory_refs(db: Session, agent_id: int,
                               app_id: int) -> List[Tuple[int, str, Optional[int], Optional[int], Optional[str]]]:
        """``(memory_id, description, recall_k, write_every_n_turns, access)`` of an agent's associations
        (overrides are None when not set), one join, app-scoped."""
        rows = db.query(AgentMemory.memory_id, AgentMemory.description, AgentMemory.recall_k,
                        AgentMemory.write_every_n_turns, AgentMemory.access).join(
            Memory, Memory.memory_id == AgentMemory.memory_id).filter(
            AgentMemory.agent_id == agent_id, Memory.app_id == app_id).order_by(Memory.name, Memory.memory_id).all()
        return [(memory_id, description, recall_k, write_every, access)
                for memory_id, description, recall_k, write_every, access in rows]

    @staticmethod
    def list_app_memory_options(db: Session, app_id: int) -> List[Tuple[int, str, str, Optional[str], int, int, str]]:
        """``(memory_id, name, scope, description, recall_k, write_every_n_turns, default_access)`` of every
        memory of an app (agent form options)."""
        rows = db.query(Memory.memory_id, Memory.name, Memory.scope, Memory.description,
                        Memory.recall_k, Memory.write_every_n_turns, Memory.default_access).filter(
            Memory.app_id == app_id).order_by(Memory.name, Memory.memory_id).all()
        return [(memory_id, name, scope, description, recall_k, write_every, default_access)
                for memory_id, name, scope, description, recall_k, write_every, default_access in rows]

    @staticmethod
    def delete_pending_for_inheriting_links(db: Session, memory_id: int) -> None:
        """Bulk-delete the buffered turns (pending, paused and context rows) of a memory in the conversations of the
        agents whose link inherits the memory's access (``access IS NULL``); explicit links are untouched (no commit)."""
        db.query(MemoryPendingTurn).filter(
            MemoryPendingTurn.memory_id == memory_id,
            MemoryPendingTurn.conversation_id.in_(
                select(Conversation.conversation_id)
                .join(AgentMemory, AgentMemory.agent_id == Conversation.agent_id)
                .where(AgentMemory.memory_id == memory_id, AgentMemory.access.is_(None))),
        ).delete(synchronize_session=False)

    @staticmethod
    def delete_pending_for_agent_memories(db: Session, agent_id: int, memory_ids: List[int]) -> None:
        """Bulk-delete the buffered turns of the given memories in the conversations of one agent (no commit)."""
        if not memory_ids:
            return
        db.query(MemoryPendingTurn).filter(
            MemoryPendingTurn.memory_id.in_(memory_ids),
            MemoryPendingTurn.conversation_id.in_(
                select(Conversation.conversation_id).where(Conversation.agent_id == agent_id)),
        ).delete(synchronize_session=False)

    # ---- read path (per-turn resolution) ----

    @staticmethod
    def list_active_associations(db: Session, agent_id: int, app_id: int) -> List[Tuple[AgentMemory, Memory]]:
        """``(association, Memory)`` of an agent, one join filtered by ``Memory.app_id``.

        The association carries the per-agent overrides (recall_k / write_every_n_turns; None = inherit).
        The embedding service is eager-loaded (lifecycle check) so no lazy load happens later.
        """
        rows = db.query(AgentMemory, Memory).join(
            Memory, Memory.memory_id == AgentMemory.memory_id).options(
            joinedload(Memory.embedding_service)).filter(
            AgentMemory.agent_id == agent_id, Memory.app_id == app_id).order_by(Memory.name, Memory.memory_id).all()
        return [(assoc, memory) for assoc, memory in rows]

    # ---- write path (turn buffer + extraction claim) ----

    @staticmethod
    def delete_incomplete_pending(db: Session, conversation_id: int) -> None:
        """Bulk-delete a conversation's paused (``assistant_text IS NULL``) buffered turns (no commit)."""
        db.query(MemoryPendingTurn).filter(
            MemoryPendingTurn.conversation_id == conversation_id,
            MemoryPendingTurn.assistant_text.is_(None),
        ).delete(synchronize_session=False)

    @staticmethod
    def delete_pending_for_conversation(db: Session, conversation_id: int) -> None:
        """Bulk-delete every buffered turn of a conversation (no commit; conversation reset)."""
        db.query(MemoryPendingTurn).filter(
            MemoryPendingTurn.conversation_id == conversation_id).delete(synchronize_session=False)

    @staticmethod
    def add_pending_turns(db: Session, rows: List[Dict]) -> None:
        """Insert buffered turns (no commit)."""
        db.add_all([MemoryPendingTurn(**row) for row in rows])
        db.flush()

    @staticmethod
    def trim_pending(db: Session, conversation_id: int, memory_id: int, cap: int) -> int:
        """Delete the oldest buffered turns of (conversation, memory) beyond ``cap`` (no commit).

        The overflow ids are found without locks; only those rows are locked (``FOR UPDATE SKIP LOCKED``: rows a
        writer is working on are left alone) and deleted. Returns the number deleted.
        """
        overflow = db.execute(
            select(MemoryPendingTurn.id).where(
                MemoryPendingTurn.conversation_id == conversation_id, MemoryPendingTurn.memory_id == memory_id)
            .order_by(MemoryPendingTurn.id.desc()).offset(cap)
        ).scalars().all()
        if not overflow:
            return 0
        ids = db.execute(
            select(MemoryPendingTurn.id).where(MemoryPendingTurn.id.in_(overflow)).with_for_update(skip_locked=True)
        ).scalars().all()
        if ids:
            db.query(MemoryPendingTurn).filter(MemoryPendingTurn.id.in_(ids)).delete(synchronize_session=False)
        return len(ids)

    @staticmethod
    def complete_paused_turns(db: Session, conversation_id: int, assistant_text: str) -> int:
        """Fill the paused turns of a conversation with the final answer (no commit). Returns rows updated."""
        return db.query(MemoryPendingTurn).filter(
            MemoryPendingTurn.conversation_id == conversation_id,
            MemoryPendingTurn.assistant_text.is_(None),
        ).update({MemoryPendingTurn.assistant_text: assistant_text}, synchronize_session=False)

    @staticmethod
    def get_memory_updated_at(db: Session, conversation_id: int):
        return db.execute(select(Conversation.memory_updated_at).where(
            Conversation.conversation_id == conversation_id)).scalar_one_or_none()

    @staticmethod
    def mark_memory_updated(db: Session, conversation_id: int) -> None:
        """Stamp the conversation's last memory change (no commit); its ``updated_at`` (activity) is kept."""
        db.execute(update(Conversation).where(Conversation.conversation_id == conversation_id).values(
            memory_updated_at=func.now(), updated_at=Conversation.updated_at))

    @staticmethod
    def count_complete_pending(db: Session, conversation_id: int, memory_id: int) -> int:
        """Completed buffered turns of (conversation, memory); context rows excluded."""
        return db.query(func.count(MemoryPendingTurn.id)).filter(
            MemoryPendingTurn.conversation_id == conversation_id,
            MemoryPendingTurn.memory_id == memory_id,
            MemoryPendingTurn.assistant_text.isnot(None),
            MemoryPendingTurn.processed_at.is_(None),
        ).scalar() or 0

    @staticmethod
    def pending_counts(db: Session, conversation_id: int, memory_ids: List[int]) -> Dict[int, Tuple[int, int]]:
        """``{memory_id: (rows, completed)}`` for a conversation (one grouped query). ``rows`` counts every row of
        the pair (pending, paused and context) for the 200 cap; ``completed`` only the completed pending ones
        (the cadence N)."""
        rows = db.query(
            MemoryPendingTurn.memory_id, func.count(MemoryPendingTurn.id),
            func.count(MemoryPendingTurn.id).filter(MemoryPendingTurn.assistant_text.isnot(None),
                                                    MemoryPendingTurn.processed_at.is_(None)),
        ).filter(MemoryPendingTurn.conversation_id == conversation_id,
                 MemoryPendingTurn.memory_id.in_(memory_ids)).group_by(MemoryPendingTurn.memory_id).all()
        return {memory_id: (total, complete) for memory_id, total, complete in rows}

    @staticmethod
    def read_complete_batch(db: Session, conversation_id: int, memory_id: int, limit: int) -> List[MemoryPendingTurn]:
        """The oldest ``limit`` completed buffered turns of (conversation, memory), context rows excluded.
        Plain read: no row locks."""
        return db.query(MemoryPendingTurn).filter(
            MemoryPendingTurn.conversation_id == conversation_id,
            MemoryPendingTurn.memory_id == memory_id,
            MemoryPendingTurn.assistant_text.isnot(None),
            MemoryPendingTurn.processed_at.is_(None),
        ).order_by(MemoryPendingTurn.id).limit(limit).all()

    @staticmethod
    def read_context_turns(db: Session, conversation_id: int, memory_id: int) -> List[MemoryPendingTurn]:
        """Context rows (already processed) of (conversation, memory), ascending id. Plain read: no row locks."""
        return db.query(MemoryPendingTurn).filter(
            MemoryPendingTurn.conversation_id == conversation_id,
            MemoryPendingTurn.memory_id == memory_id,
            MemoryPendingTurn.processed_at.isnot(None),
        ).order_by(MemoryPendingTurn.id).all()

    @staticmethod
    def retire_processed(
        db: Session, conversation_id: int, memory_id: int, silo_user_id: Optional[int],
        external_id: Optional[str], ids: List[int], context_turns: int,
    ) -> None:
        """Success path of an extraction (no commit): of the silo key's context rows plus the processed ``ids``, the
        newest ``context_turns`` stay as context (``processed_at`` set) and the rest are deleted. Old context rows
        are counted too: a batch smaller than ``context_turns`` keeps the older context instead of dropping it.

        The old context rows were not locked by the caller: SKIP LOCKED avoids a lock-order inversion (deadlock)
        with purges/cascades that lock them first; a skipped row is being deleted by that purge anyway."""
        old_context = db.execute(select(MemoryPendingTurn.id).where(
            MemoryPendingTurn.conversation_id == conversation_id,
            MemoryPendingTurn.memory_id == memory_id,
            MemoryPendingTurn.silo_user_id.is_not_distinct_from(silo_user_id),
            MemoryPendingTurn.external_id.is_not_distinct_from(external_id),
            MemoryPendingTurn.processed_at.isnot(None),
        ).order_by(MemoryPendingTurn.id).with_for_update(skip_locked=True)).scalars().all()  # id order, as lock_existing_pending
        keep = set(sorted([*old_context, *ids], reverse=True)[:max(0, context_turns)])
        new_context = [i for i in ids if i in keep]
        if new_context:
            db.execute(update(MemoryPendingTurn).where(MemoryPendingTurn.id.in_(new_context))
                       .values(processed_at=func.now()).execution_options(synchronize_session=False))
        rest = [i for i in (*old_context, *ids) if i not in keep]
        if rest:
            db.execute(delete(MemoryPendingTurn).where(MemoryPendingTurn.id.in_(rest))
                       .execution_options(synchronize_session=False))

    @staticmethod
    def lock_existing_pending(db: Session, ids: List[int]) -> List[int]:
        """Ids among ``ids`` that still exist, locked ``FOR UPDATE`` until the caller's commit (short transactions
        under a bounded ``lock_timeout`` only). Rows deleted meanwhile (reset, unlink, purge) are not returned."""
        return list(db.execute(
            select(MemoryPendingTurn.id).where(MemoryPendingTurn.id.in_(ids))
            .order_by(MemoryPendingTurn.id).with_for_update()).scalars().all())

    @staticmethod
    def get_conversation_exclusion(db: Session, conversation_id: int) -> Optional[bool]:
        """``memory_excluded`` of a conversation, ``None`` when it no longer exists."""
        return db.execute(select(Conversation.memory_excluded).where(
            Conversation.conversation_id == conversation_id)).scalar_one_or_none()

    @staticmethod
    def try_session_lock(bind, key: int):
        """Non-blocking SESSION-level advisory lock on a dedicated connection of ``bind`` (an Engine), with no
        transaction left open (committed right after acquiring). Returns that connection, or None when someone else
        holds ``key``. Release with :meth:`release_session_lock`."""
        conn = bind.connect()
        try:
            got = conn.execute(select(func.pg_try_advisory_lock(key))).scalar()
            conn.commit()  # end the transaction; a session-level lock survives it
        except Exception:
            conn.invalidate()
            conn.close()
            raise
        if not got:
            conn.close()
            return None
        return conn

    @staticmethod
    def release_session_lock(conn, key: int) -> None:
        """Release the lock and return the connection; a failed unlock drops the physical connection (which
        releases every session lock it holds)."""
        try:
            conn.execute(select(func.pg_advisory_unlock(key)))
            conn.commit()
        except Exception:
            conn.invalidate()
        finally:
            conn.close()

    @staticmethod
    def try_acquire_lease(db: Session, conversation_id: int, memory_id: int):
        """Non-blocking SESSION-level advisory lock for one (conversation, memory) extraction.

        Pinned to a dedicated connection (a pooled session would hand the lock to another checkout) that is NOT in
        a transaction while held. Returns that connection, or ``None`` when another worker holds the lease. The
        caller must pass it to :meth:`release_lease`. Key space: the single-bigint form never overlaps the
        two-int ``MEMORY_SILO_LOCK_NS`` locks.
        """
        return MemoryRepository.try_session_lock(db.get_bind(), _lease_key(conversation_id, memory_id))

    @staticmethod
    def release_lease(conn, conversation_id: int, memory_id: int) -> None:
        """Release the lease and return the connection (see :meth:`release_session_lock`)."""
        MemoryRepository.release_session_lock(conn, _lease_key(conversation_id, memory_id))

    @staticmethod
    def _buffer_pairs():
        """One row per (conversation, memory) pair of the buffer: ``last_activity`` (newest ``create_date`` of ANY of
        its rows: pending, paused or context) and ``complete`` (completed pending turns). ponytail: one full aggregate
        of the bounded table (200 rows per pair) per call, no index; add one if the sweep is measured to matter."""
        t = MemoryPendingTurn
        return (select(t.conversation_id, t.memory_id, func.max(t.create_date).label("last_activity"),
                       func.count().filter(t.assistant_text.isnot(None), t.processed_at.is_(None)).label("complete"))
                .group_by(t.conversation_id, t.memory_id).subquery())

    @staticmethod
    def list_idle_flush_candidates(db: Session, idle_hours: int) -> List[Tuple[int, int]]:
        """``(conversation_id, memory_id)`` pairs idle for more than ``idle_hours`` with completed pending turns, whose
        conversation is not excluded, whose agent has conversation memory and memory on, and whose link exists with
        write access; oldest last activity first (ties by ids). No commit."""
        p = MemoryRepository._buffer_pairs()
        rows = db.execute(
            select(p.c.conversation_id, p.c.memory_id)
            .join(Conversation, Conversation.conversation_id == p.c.conversation_id)
            .join(Agent, Agent.agent_id == Conversation.agent_id)
            .join(AgentMemory, and_(AgentMemory.agent_id == Conversation.agent_id,
                                    AgentMemory.memory_id == p.c.memory_id))
            .join(Memory, Memory.memory_id == p.c.memory_id)
            .where(p.c.complete > 0,
                   p.c.last_activity < func.now() - func.make_interval(0, 0, 0, 0, idle_hours),
                   Conversation.memory_excluded.is_(False), Agent.has_memory.is_(True),
                   Agent.memory_enabled.is_(True),
                   func.coalesce(AgentMemory.access, Memory.default_access).in_(WRITE_ACCESS))
            .order_by(p.c.last_activity, p.c.conversation_id, p.c.memory_id)).all()
        return [tuple(r) for r in rows]

    @staticmethod
    def delete_expired_context(db: Session, batch: int, retention_days: int) -> int:
        """Delete up to ``batch`` CONTEXT rows (``processed_at`` set) of pairs inactive for more than
        ``retention_days``. Inactivity is evaluated in the same statement as the delete. Never touches pending or
        paused rows. No commit; returns the rows deleted."""
        p = MemoryRepository._buffer_pairs()
        t = aliased(MemoryPendingTurn, name="t")  # alias: no auto-correlation with the DELETE target
        ids = (select(t.id)
               .join(p, and_(p.c.conversation_id == t.conversation_id, p.c.memory_id == t.memory_id))
               .where(t.processed_at.isnot(None),
                      p.c.last_activity < func.now() - func.make_interval(0, 0, 0, retention_days))
               .limit(batch)
               .with_for_update(of=t, skip_locked=True))
        return db.query(MemoryPendingTurn).filter(MemoryPendingTurn.id.in_(ids)).delete(synchronize_session=False)

    @staticmethod
    def delete_pending_by_ids(db: Session, ids: List[int]) -> None:
        """Bulk-delete buffered turns by id (no commit)."""
        if ids:
            db.query(MemoryPendingTurn).filter(MemoryPendingTurn.id.in_(ids)).delete(synchronize_session=False)

    @staticmethod
    def get_link_access(db: Session, agent_id: int, memory_id: int) -> Optional[Tuple[Optional[str], str]]:
        """``(link access, memory default_access)`` of an agent-memory link (one query), or None when unlinked."""
        row = db.query(AgentMemory.access, Memory.default_access).join(
            Memory, Memory.memory_id == AgentMemory.memory_id).filter(
            AgentMemory.agent_id == agent_id, AgentMemory.memory_id == memory_id).first()
        return None if row is None else (row[0], row[1])
