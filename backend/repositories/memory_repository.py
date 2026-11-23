from typing import Dict, List, Optional, Tuple

from sqlalchemy import and_, column, delete, func, select, table, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.orm import Session, joinedload, selectinload

from models.agent import Agent
from models.conversation import Conversation
from models.memory import AgentMemory, Memory, MemoryPendingTurn
from models.silo import Silo
from repositories.internal_chat_repository import set_local_timeouts


# Namespace (first int4 key) of the per-silo advisory lock shared by purge/reset and the memory writer.
MEMORY_SILO_LOCK_NS = 0x4D454D53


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
    def get_ids_in_app(db: Session, memory_ids: set, app_id: int) -> set:
        """Return the subset of memory_ids that belong to the app."""
        if app_id is None:
            raise ValueError("app_id is required")
        if not memory_ids:
            return set()
        rows = db.query(Memory.memory_id).filter(
            Memory.memory_id.in_(memory_ids), Memory.app_id == app_id
        ).all()
        return {r.memory_id for r in rows}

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
    def create_agent_association(db: Session, agent_id: int, memory_id: int,
                                 description: Optional[str] = None) -> AgentMemory:
        """Add an agent-memory association (no commit)."""
        assoc = AgentMemory(agent_id=agent_id, memory_id=memory_id, description=description)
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
    def list_agents_for_memory(db: Session, memory_id: int, app_id: int) -> List[Tuple[int, str]]:
        """``(agent_id, name)`` of the app's agents linked to a memory (one join)."""
        rows = db.query(Agent.agent_id, Agent.name).join(AgentMemory, AgentMemory.agent_id == Agent.agent_id).filter(
            AgentMemory.memory_id == memory_id, Agent.app_id == app_id, Agent.visible_clause()).order_by(Agent.name, Agent.agent_id).all()
        return [(agent_id, name) for agent_id, name in rows]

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
        if db.execute(select(func.to_regclass("langchain_pg_collection"))).scalar() is None:
            return
        if db.execute(select(func.to_regclass("langchain_pg_embedding"))).scalar() is None:
            return
        coll = table("langchain_pg_collection", column("uuid"), column("name"))
        emb = table("langchain_pg_embedding", column("collection_id"))
        name = f"silo_{int(silo_id)}"
        db.execute(delete(emb).where(emb.c.collection_id.in_(select(coll.c.uuid).where(coll.c.name == name))))
        db.execute(delete(coll).where(coll.c.name == name))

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
    def list_agent_memory_refs(db: Session, agent_id: int, app_id: int) -> List[Tuple[int, str]]:
        """``(memory_id, description)`` of an agent's associations, one join, app-scoped."""
        rows = db.query(AgentMemory.memory_id, AgentMemory.description).join(
            Memory, Memory.memory_id == AgentMemory.memory_id).filter(
            AgentMemory.agent_id == agent_id, Memory.app_id == app_id).order_by(Memory.name, Memory.memory_id).all()
        return [(memory_id, description) for memory_id, description in rows]

    @staticmethod
    def list_app_memory_options(db: Session, app_id: int) -> List[Tuple[int, str, str]]:
        """``(memory_id, name, scope)`` of every memory of an app (agent form options)."""
        rows = db.query(Memory.memory_id, Memory.name, Memory.scope).filter(
            Memory.app_id == app_id).order_by(Memory.name, Memory.memory_id).all()
        return [(memory_id, name, scope) for memory_id, name, scope in rows]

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
    def list_active_associations(db: Session, agent_id: int, app_id: int) -> List[Tuple[str, Memory]]:
        """``(association description, Memory)`` of an agent, one join filtered by ``Memory.app_id``.

        The embedding service is eager-loaded (lifecycle check) so no lazy load happens later.
        """
        rows = db.query(AgentMemory.description, Memory).join(
            Memory, Memory.memory_id == AgentMemory.memory_id).options(
            joinedload(Memory.embedding_service)).filter(
            AgentMemory.agent_id == agent_id, Memory.app_id == app_id).order_by(Memory.name, Memory.memory_id).all()
        return [(description, memory) for description, memory in rows]
