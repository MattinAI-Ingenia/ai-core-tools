"""Real-DB tests: MemorySiloService.get_or_create_silo is race-safe (AC-3) and isolation holds.

Uses real committed rows via independent SessionLocal() sessions (threads), cleaned up in teardown.
"""
import threading
import uuid

import pytest
from sqlalchemy import text

from db.database import SessionLocal
from models.app import App
from models.embedding_service import EmbeddingService
from models.memory import Memory
from models.silo import Silo
from models.user import User
from repositories.memory_repository import MEMORY_SILO_LOCK_NS, MemoryRepository
from services.memory_silo_service import MemorySiloService, SiloKey, hash_external_id

pytestmark = pytest.mark.integration


@pytest.fixture
def world(test_engine):
    tag = uuid.uuid4().hex[:8]
    s = SessionLocal()
    try:
        user = User(email=f"ms-{tag}@x.io", name="u", is_active=True)
        s.add(user)
        s.flush()
        app = App(name=f"app-{tag}", slug=f"app-{tag}", owner_id=user.user_id, agent_rate_limit=0, max_file_size_mb=10)
        s.add(app)
        s.flush()
        es = EmbeddingService(name="e", provider="OpenAI", app_id=app.app_id)
        s.add(es)
        s.flush()
        mems = {}
        for scope in ("user", "open"):
            m = Memory(app_id=app.app_id, name=f"m-{scope}", scope=scope, embedding_service_id=es.service_id,
                       extraction_prompt="p")
            s.add(m)
            s.flush()
            mems[scope] = m.memory_id
        s.commit()
        ids = dict(user=user.user_id, app=app.app_id, es=es.service_id, mems=mems)
    finally:
        s.close()
    yield ids
    with test_engine.begin() as c:
        c.execute(text("SET LOCAL lock_timeout = '5s'"))
        c.execute(text('DELETE FROM "Silo" WHERE app_id = :a'), {"a": ids["app"]})
        c.execute(text('DELETE FROM "Memory" WHERE app_id = :a'), {"a": ids["app"]})
        c.execute(text("DELETE FROM embedding_service WHERE service_id = :e"), {"e": ids["es"]})
        c.execute(text('DELETE FROM "App" WHERE app_id = :a'), {"a": ids["app"]})
        c.execute(text('DELETE FROM "User" WHERE user_id = :u'), {"u": ids["user"]})


def _race(memory_id, n, key):
    barrier = threading.Barrier(n)
    out, errs = [], []

    def worker():
        s = SessionLocal()
        try:
            memory = s.get(Memory, memory_id)
            barrier.wait(timeout=10)
            silo = MemorySiloService.get_or_create_silo(s, memory, key)
            out.append(silo.silo_id)
        except Exception as exc:  # pragma: no cover - asserted below
            errs.append(exc)
        finally:
            s.close()

    ts = [threading.Thread(target=worker, daemon=True) for _ in range(n)]
    [t.start() for t in ts]
    [t.join(timeout=30) for t in ts]
    return out, errs


@pytest.mark.parametrize("scope,kind", [("user", "u"), ("user", "e"), ("open", "o")])
def test_concurrent_first_use_creates_exactly_one_silo(world, scope, kind):
    memory_id = world["mems"][scope]
    key = {"u": SiloKey("u", world["user"], None), "e": SiloKey("e", None, hash_external_id("ext-1")),
           "o": SiloKey("o", None, None)}[kind]
    out, errs = _race(memory_id, 8, key)
    assert not errs, errs
    assert len(out) == 8 and len(set(out)) == 1
    s = SessionLocal()
    try:
        assert s.query(Silo).filter(Silo.memory_id == memory_id).count() == 1
        silo = s.get(Silo, out[0])
        assert silo.app_id == world["app"] and silo.silo_type == "MEMORY"
    finally:
        s.close()


def test_isolation_between_keys_and_idempotence(world):
    """AC-11: user / external / open keys give three distinct silos; repeating a key returns the same one."""
    db = SessionLocal()
    try:
        memory = db.get(Memory, world["mems"]["user"])
        ku = SiloKey("u", world["user"], None)
        ke = SiloKey("e", None, hash_external_id("other"))
        ko = SiloKey("o", None, None)
        a, b, c = (MemorySiloService.get_or_create_silo(db, memory, k) for k in (ku, ke, ko))
        assert len({a.silo_id, b.silo_id, c.silo_id}) == 3
        assert MemorySiloService.get_or_create_silo(db, memory, ku).silo_id == a.silo_id
        assert MemorySiloService.get_or_create_silo(db, memory, ke).silo_id == b.silo_id
        assert MemorySiloService.get_silo_for_key(db, memory.memory_id, world["app"],
                                                  SiloKey("e", None, "x" * 64)) is None  # read-only
        assert b.external_id == hash_external_id("other")
    finally:
        db.close()


def test_creation_ignores_full_tier_quota(world):
    """AC-15: with the silo quota exhausted (SaaS), creating a memory silo works and the count is unchanged."""
    from unittest.mock import patch

    from fastapi import HTTPException

    from services.tier_enforcement_service import TierEnforcementService

    db = SessionLocal()
    try:
        db.add(Silo(name="visible", app_id=world["app"], silo_type="CUSTOM", embedding_service_id=world["es"]))
        db.commit()
        memory = db.get(Memory, world["mems"]["open"])

        def check():
            with patch("services.tier_enforcement_service.is_self_managed", return_value=False), \
                    patch("services.tier_enforcement_service.TierConfigRepository") as repo, \
                    patch("services.tier_enforcement_service._get_effective_tier", return_value="free"):
                repo.return_value.get_limit.return_value = 1
                with pytest.raises(HTTPException) as exc:
                    TierEnforcementService.check_resource_limit(db, world["app"], "silos")
            return exc.value.detail

        before = check()
        assert "(1/1)" in before
        silo = MemorySiloService.get_or_create_silo(db, memory, SiloKey("o", None, None))
        assert silo is not None and silo.memory_id == memory.memory_id
        assert check() == before
    finally:
        db.close()


def test_zero_budget_is_incomplete_then_retry_completes(world):
    from unittest.mock import MagicMock, patch

    db = SessionLocal()
    try:
        memory = db.get(Memory, world["mems"]["user"])
        MemorySiloService.get_or_create_silo(db, memory, SiloKey("u", world["user"], None))
        MemorySiloService.get_or_create_silo(db, memory, SiloKey("o", None, None))
        db.rollback()
        with patch("services.memory_silo_service._get_vector_store", return_value=MagicMock()):
            with patch("services.memory_silo_service.PURGE_TIME_BUDGET_S", 0):
                first = MemorySiloService.delete_memory_silos(db, memory)
            assert not first.complete and len(first.failed_ids) == 2 and not first.purged_ids
            assert db.query(Silo).filter(Silo.memory_id == memory.memory_id).count() == 2
            second = MemorySiloService.delete_memory_silos(db, memory)
            assert second.complete and len(second.purged_ids) == 2
            assert db.query(Silo).filter(Silo.memory_id == memory.memory_id).count() == 0
    finally:
        db.close()


def test_purge_two_silos_sharing_embedding_service_and_idempotent(world):
    from unittest.mock import MagicMock, patch

    db = SessionLocal()
    try:
        memory = db.get(Memory, world["mems"]["user"])
        ids = {
            MemorySiloService.get_or_create_silo(db, memory, SiloKey("u", world["user"], None)).silo_id,
            MemorySiloService.get_or_create_silo(db, memory, SiloKey("e", None, hash_external_id("ext-2"))).silo_id,
        }
        memory_id = memory.memory_id
        store = MagicMock()
        with patch("services.memory_silo_service._get_vector_store", return_value=store):
            res = MemorySiloService.delete_memory_silos(db, memory)
            assert res.complete and set(res.purged_ids) == ids and len(res.purged_ids) == 2
            assert db.query(Silo).filter(Silo.memory_id == memory_id).count() == 0
            assert MemorySiloService.delete_memory_silos(db, memory).complete  # nothing left: still fine
    finally:
        db.close()


def test_delete_user_silos_across_two_memories_sharing_embedding_service(world):
    from unittest.mock import MagicMock, patch

    db = SessionLocal()
    try:
        m2 = Memory(app_id=world["app"], name="m-user-2", scope="user", embedding_service_id=world["es"],
                    extraction_prompt="p")
        db.add(m2)
        db.commit()
        m1 = db.get(Memory, world["mems"]["user"])
        ids = {
            MemorySiloService.get_or_create_silo(db, m1, SiloKey("u", world["user"], None)).silo_id,
            MemorySiloService.get_or_create_silo(db, m2, SiloKey("u", world["user"], None)).silo_id,
        }
        assert len(MemoryRepository.list_silos_for_user(db, world["user"])) == 2
        db.rollback()
        with patch("services.memory_silo_service._get_vector_store", return_value=MagicMock()):
            res = MemorySiloService.delete_user_silos(db, world["user"])
        assert res.complete and set(res.purged_ids) == ids
        assert MemoryRepository.list_silos_for_user(db, world["user"]) == []
    finally:
        db.close()


def test_purge_lock_timeout_is_failed_within_budget_then_retry_completes(world):
    """H2: a writer holding the shared silo lock makes the purge incomplete (row kept); after release it completes."""
    import time
    from unittest.mock import MagicMock, patch

    from sqlalchemy import func, select

    db = SessionLocal()
    try:
        memory = db.get(Memory, world["mems"]["open"])
        silo_id = MemorySiloService.get_or_create_silo(db, memory, SiloKey("o", None, None)).silo_id
        db.rollback()
        holder = SessionLocal()
        holder.execute(select(func.pg_advisory_xact_lock_shared(MEMORY_SILO_LOCK_NS, silo_id)))
        try:
            with patch("services.memory_silo_service.PURGE_TIME_BUDGET_S", 1), \
                    patch("services.memory_silo_service._get_vector_store", return_value=MagicMock()):
                start = time.monotonic()
                res = MemorySiloService.delete_memory_silos(db, memory)
            assert time.monotonic() - start < 5
            assert res.failed_ids == [silo_id] and not res.complete
            assert db.query(Silo).filter(Silo.silo_id == silo_id).count() == 1
        finally:
            holder.rollback()
            holder.close()
        res = MemorySiloService.delete_memory_silos(db, memory)
        assert res.complete and db.query(Silo).filter(Silo.memory_id == memory.memory_id).count() == 0
    finally:
        db.close()


def test_purge_relist_catches_silo_created_after_first_snapshot(world):
    """H3: a silo created by a writer after the purge listed the silos is still purged by the re-list."""
    from unittest.mock import MagicMock, patch

    db = SessionLocal()
    try:
        memory = db.get(Memory, world["mems"]["user"])
        MemorySiloService.get_or_create_silo(db, memory, SiloKey("o", None, None))
        real = MemorySiloService._drop_locked
        created = []

        def drop_and_create(session, snap, delete_row, deadline):
            if not created:  # a writer slips in while the first pass is running
                other = SessionLocal()
                try:
                    created.append(MemorySiloService.get_or_create_silo(
                        other, memory, SiloKey("u", world["user"], None)).silo_id)
                finally:
                    other.close()
            return real(session, snap, delete_row, deadline)

        with patch.object(MemorySiloService, "_drop_locked", side_effect=drop_and_create), \
                patch("services.memory_silo_service._get_vector_store", return_value=MagicMock()):
            res = MemorySiloService.delete_memory_silos(db, memory)
        assert res.complete and created[0] in res.purged_ids and len(res.purged_ids) == 2
        assert db.query(Silo).filter(Silo.memory_id == memory.memory_id).count() == 0
    finally:
        db.close()
