"""Real-DB tests for the memory erasure cascades and service lifecycle (step_005; AC-37..AC-41).

Committed rows via SessionLocal() (purge needs dedicated sessions); the vector store is mocked.
"""
import uuid
from unittest.mock import MagicMock, patch

import pytest
from sqlalchemy import text

from db.database import SessionLocal
from models.agent import Agent
from models.ai_service import AIService
from models.app import App
from models.app_collaborator import AppCollaborator, CollaborationRole, CollaborationStatus
from models.conversation import Conversation
from models.embedding_service import EmbeddingService
from models.memory import AgentMemory, Memory, MemoryPendingTurn
from models.silo import Silo
from models.user import User
from services.ai_service_service import AIServiceService
from services.app_collaboration_service import AppCollaborationService
from services.app_service import AppService
from services.embedding_service_service import EmbeddingServiceService
from services.memory_errors import MemoryConflictError, MemoryPurgeIncompleteError
from services.memory_service import MemoryService
from services.memory_silo_service import MemorySiloService, SiloKey
from services.service_lifecycle_service import ServiceLifecycleService
from services.user_service import UserService

pytestmark = pytest.mark.integration
STORE = "services.memory_silo_service._get_vector_store"


def _failing_store():
    store = MagicMock()
    store.delete_tenant.side_effect = store.delete_collection.side_effect = RuntimeError("boom")
    return store


@pytest.fixture
def world(test_engine):
    tag = uuid.uuid4().hex[:8]
    s = SessionLocal()
    try:
        owner = User(email=f"mc-{tag}@x.io", name="o", is_active=True)
        victim = User(email=f"mv-{tag}@x.io", name="v", is_active=True)
        s.add_all([owner, victim])
        s.flush()
        app = App(name=f"app-{tag}", slug=f"app-{tag}", owner_id=owner.user_id, agent_rate_limit=0,
                  max_file_size_mb=10)
        app2 = App(name=f"app2-{tag}", slug=f"app2-{tag}", owner_id=owner.user_id, agent_rate_limit=0,
                   max_file_size_mb=10)
        s.add_all([app, app2])
        s.flush()
        es = EmbeddingService(name="e", provider="OpenAI", app_id=app.app_id)
        es_free = EmbeddingService(name="e-free", provider="OpenAI", app_id=app.app_id)
        es2 = EmbeddingService(name="e2", provider="OpenAI", app_id=app2.app_id)
        ai = AIService(name="x", provider="OpenAI", app_id=app.app_id)
        s.add_all([es, es_free, es2, ai])
        s.commit()
        ids = dict(owner=owner.user_id, victim=victim.user_id, app=app.app_id, app2=app2.app_id,
                   es=es.service_id, es_free=es_free.service_id, es2=es2.service_id, ai=ai.service_id)
    finally:
        s.close()
    yield ids
    apps = [ids["app"], ids["app2"]]
    with test_engine.begin() as c:
        c.execute(text("SET LOCAL lock_timeout = '5s'"))
        for sql in (
            'DELETE FROM "Silo" WHERE app_id = ANY(:a)',
            'DELETE FROM "Conversation" WHERE agent_id IN (SELECT agent_id FROM "Agent" WHERE app_id = ANY(:a))',
            'DELETE FROM "Agent" WHERE app_id = ANY(:a)',
            'DELETE FROM "Memory" WHERE app_id = ANY(:a)',
            'DELETE FROM "AppCollaborator" WHERE app_id = ANY(:a)',
            'DELETE FROM "AIService" WHERE app_id = ANY(:a)',
            "DELETE FROM embedding_service WHERE app_id = ANY(:a)",
            'DELETE FROM "App" WHERE app_id = ANY(:a)',
        ):
            c.execute(text(sql), {"a": apps})
        c.execute(text('DELETE FROM "User" WHERE user_id = ANY(:u)'), {"u": [ids["owner"], ids["victim"]]})


def _memory(db, app_id, es_id, name, scope="user", ai_service_id=None) -> Memory:
    m = Memory(app_id=app_id, name=name, scope=scope, embedding_service_id=es_id, extraction_prompt="p",
               ai_service_id=ai_service_id)
    db.add(m)
    db.commit()
    return m


def _silo(db, memory: Memory, user_id=None, external=None):
    key = SiloKey('u', user_id, None) if user_id else SiloKey('e', None, external) if external else SiloKey('o', None, None)
    return MemorySiloService.get_or_create_silo(db, memory, key)


def _agent(db, app_id, name="a") -> Agent:
    ag = Agent(name=name, app_id=app_id, type="agent", memory_max_messages=20, memory_max_tokens=4000,
               memory_summarize_threshold=10, temperature=0.7)
    db.add(ag)
    db.commit()
    return ag


def _silo_count(db, **filters) -> int:
    db.expire_all()
    return db.query(Silo).filter_by(**filters).count()


def test_delete_app_purges_memories_and_silos(world):  # AC-38
    db = SessionLocal()
    try:
        m = _memory(db, world["app"], world["es"], "m1")
        mo = _memory(db, world["app"], world["es"], "m2", scope="open")
        _silo(db, m, user_id=world["victim"])
        _silo(db, mo)
        store = MagicMock()
        with patch(STORE, return_value=store):
            assert AppService(db).delete_app(world["app"]) is True
        db.expire_all()
        assert db.get(App, world["app"]) is None
        assert db.query(Silo).filter(Silo.app_id == world["app"]).count() == 0
        assert db.query(Memory).filter(Memory.app_id == world["app"]).count() == 0
    finally:
        db.close()


def test_delete_app_incomplete_purge_propagates_and_is_retryable(world):  # AC-38 / purge contract
    db = SessionLocal()
    try:
        m = _memory(db, world["app"], world["es"], "m1", scope="open")
        mid = m.memory_id
        _silo(db, m)
        # QDRANT silos hit the (mocked) store; PGVECTOR ones never do, so force the type.
        db.query(Memory).filter_by(memory_id=mid).update({"vector_db_type": "QDRANT"})
        db.query(Silo).filter_by(memory_id=mid).update({"vector_db_type": "QDRANT"})
        db.commit()
        with patch(STORE, return_value=_failing_store()):
            with pytest.raises(MemoryPurgeIncompleteError):
                AppService(db).delete_app(world["app"])
        db.expire_all()
        assert db.get(App, world["app"]) is not None and db.get(Memory, mid) is not None
        with patch(STORE, return_value=MagicMock()):
            assert AppService(db).delete_app(world["app"]) is True
    finally:
        db.close()


def test_delete_app_late_silo_maps_to_incomplete(world):  # silo created after the purge -> NO ACTION FK
    db = SessionLocal()
    try:
        m = _memory(db, world["app"], world["es"], "m1", scope="open")
        real = MemoryService._purge_in_own_session

        def purge_then_late_silo(memory_id, app_id, reset_only=False, deadline=None):
            real(memory_id, app_id, reset_only, deadline)
            _silo(SessionLocal(), m, external="a" * 64)

        with patch.object(MemoryService, "_purge_in_own_session", side_effect=purge_then_late_silo):
            with pytest.raises(MemoryPurgeIncompleteError):
                AppService(db).delete_app(world["app"])
        db.expire_all()
        assert db.get(App, world["app"]) is not None
    finally:
        db.close()


def test_delete_user_purges_user_silos_everywhere_keeps_open_and_pending(world):  # AC-39
    db = SessionLocal()
    try:
        v = world["victim"]
        m1 = _memory(db, world["app"], world["es"], "u1")
        m2 = _memory(db, world["app2"], world["es2"], "u2")
        mo = _memory(db, world["app"], world["es"], "open", scope="open")
        _silo(db, m1, user_id=v)
        _silo(db, m2, user_id=v)
        _silo(db, mo)
        ag = _agent(db, world["app"])
        conv = Conversation(agent_id=ag.agent_id, user_id=v, session_id=f"s-{uuid.uuid4().hex}")
        other = Conversation(agent_id=ag.agent_id, user_id=world["owner"], session_id=f"s-{uuid.uuid4().hex}")
        db.add_all([conv, other])
        db.commit()
        db.add_all([
            MemoryPendingTurn(conversation_id=conv.conversation_id, memory_id=mo.memory_id, user_text="t"),
            MemoryPendingTurn(conversation_id=other.conversation_id, memory_id=mo.memory_id, user_text="keep"),
        ])
        db.commit()
        with patch(STORE, return_value=MagicMock()):
            assert UserService.delete_user(db, v, actor_user_id=world["owner"], mode="block") is True
        db.expire_all()
        assert db.get(User, v) is None
        assert db.query(Silo).filter(Silo.memory_id.in_([m1.memory_id, m2.memory_id])).count() == 0
        assert db.query(Silo).filter(Silo.memory_id == mo.memory_id).count() == 1  # open silo stays
        turns = db.query(MemoryPendingTurn).all()
        assert [t.user_text for t in turns if t.memory_id == mo.memory_id] == ["keep"]
    finally:
        db.close()


def test_delete_user_incomplete_purge_keeps_user(world):  # AC-39 / purge contract
    db = SessionLocal()
    try:
        m = _memory(db, world["app"], world["es"], "u1")
        db.query(Memory).filter_by(memory_id=m.memory_id).update({"vector_db_type": "QDRANT"})
        db.commit()
        s = _silo(db, m, user_id=world["victim"])
        db.query(Silo).filter_by(silo_id=s.silo_id).update({"vector_db_type": "QDRANT"})
        db.commit()
        with patch(STORE, return_value=_failing_store()):
            with pytest.raises(MemoryPurgeIncompleteError):
                UserService.delete_user(db, world["victim"], actor_user_id=world["owner"], mode="block")
        db.expire_all()
        assert db.get(User, world["victim"]) is not None
        assert _silo_count(db, silo_id=s.silo_id) == 1
    finally:
        db.close()


def test_delete_user_late_silo_maps_to_incomplete(world):  # Silo.user_id FK NO ACTION
    db = SessionLocal()
    try:
        m = _memory(db, world["app"], world["es"], "u1")
        with patch.object(MemoryService, "purge_user_silos",
                          side_effect=lambda uid, **kw: _silo(SessionLocal(), m, user_id=uid)):
            with pytest.raises(MemoryPurgeIncompleteError):
                UserService.delete_user(db, world["victim"], actor_user_id=world["owner"], mode="block")
        db.expire_all()
        assert db.get(User, world["victim"]) is not None
    finally:
        db.close()


def test_remove_member_purges_only_that_apps_user_silos(world):  # AC-40
    db = SessionLocal()
    try:
        v = world["victim"]
        m1 = _memory(db, world["app"], world["es"], "u1")
        m2 = _memory(db, world["app2"], world["es2"], "u2")
        mo = _memory(db, world["app"], world["es"], "open", scope="open")
        _silo(db, m1, user_id=v)
        _silo(db, m2, user_id=v)
        _silo(db, mo)
        db.add(AppCollaborator(app_id=world["app"], user_id=v, role=CollaborationRole.EDITOR,
                               status=CollaborationStatus.ACCEPTED))
        db.commit()
        with patch(STORE, return_value=MagicMock()):
            assert AppCollaborationService(db).remove_collaborator(world["app"], v, world["owner"]) is True
        assert _silo_count(db, memory_id=m1.memory_id) == 0
        assert _silo_count(db, memory_id=m2.memory_id) == 1  # other App untouched
        assert _silo_count(db, memory_id=mo.memory_id) == 1
        assert db.query(AppCollaborator).filter_by(app_id=world["app"], user_id=v).count() == 0
    finally:
        db.close()


def test_remove_member_incomplete_purge_keeps_membership(world):  # AC-40 / purge contract
    db = SessionLocal()
    try:
        v = world["victim"]
        m = _memory(db, world["app"], world["es"], "u1")
        db.query(Memory).filter_by(memory_id=m.memory_id).update({"vector_db_type": "QDRANT"})
        db.commit()
        s = _silo(db, m, user_id=v)
        db.query(Silo).filter_by(silo_id=s.silo_id).update({"vector_db_type": "QDRANT"})
        db.add(AppCollaborator(app_id=world["app"], user_id=v, role=CollaborationRole.EDITOR,
                               status=CollaborationStatus.ACCEPTED))
        db.commit()
        with patch(STORE, return_value=_failing_store()):
            with pytest.raises(MemoryPurgeIncompleteError):
                AppCollaborationService(db).remove_collaborator(world["app"], v, world["owner"])
        assert db.query(AppCollaborator).filter_by(app_id=world["app"], user_id=v).count() == 1
    finally:
        db.close()


def test_delete_agent_keeps_silos_and_conversation_delete_drops_buffer(world):  # AC-41
    from services.agent_service import AgentService

    db = SessionLocal()
    try:
        m = _memory(db, world["app"], world["es"], "m1", scope="open")
        _silo(db, m)
        ag = _agent(db, world["app"])
        agent_id = ag.agent_id
        db.add(AgentMemory(agent_id=agent_id, memory_id=m.memory_id, description="d"))
        conv = Conversation(agent_id=agent_id, user_id=world["owner"], session_id=f"s-{uuid.uuid4().hex}")
        db.add(conv)
        db.commit()
        conv_id = conv.conversation_id
        db.add(MemoryPendingTurn(conversation_id=conv_id, memory_id=m.memory_id, user_text="t"))
        db.commit()
        db.delete(db.get(Conversation, conv_id))
        db.commit()
        assert db.query(MemoryPendingTurn).filter_by(conversation_id=conv_id).count() == 0
        assert AgentService().delete_agent(db, agent_id) is True
        db.expire_all()
        assert db.query(AgentMemory).filter_by(memory_id=m.memory_id).count() == 0
        assert db.get(Memory, m.memory_id) is not None
        assert _silo_count(db, memory_id=m.memory_id) == 1
    finally:
        db.close()


def test_embedding_service_in_use_blocks_delete(world):  # AC-37
    db = SessionLocal()
    try:
        _memory(db, world["app"], world["es"], "m1")
        with pytest.raises(MemoryConflictError):
            EmbeddingServiceService.delete_embedding_service(db, world["app"], world["es"])
        assert db.get(EmbeddingService, world["es"]) is not None
        assert EmbeddingServiceService.delete_embedding_service(db, world["app"], world["es_free"]) is True
    finally:
        db.close()


def test_delete_ai_service_nulls_memory_override(world):  # AC-37
    db = SessionLocal()
    try:
        m = _memory(db, world["app"], world["es"], "m1", ai_service_id=world["ai"])
        assert AIServiceService.delete_ai_service(db, world["app"], world["ai"]) is True
        db.expire_all()
        assert db.get(Memory, m.memory_id).ai_service_id is None
    finally:
        db.close()


def test_used_by_lists_memories(world):  # AC-37
    db = SessionLocal()
    try:
        m = _memory(db, world["app"], world["es"], "m1", ai_service_id=world["ai"])
        emb = ServiceLifecycleService.get_usage(db, "embedding", world["es"], world["app"])
        assert [(x.memory_id, x.roles, x.name) for x in emb.memories] == [(m.memory_id, ["embedding"], "m1")]
        ai = ServiceLifecycleService.get_usage(db, "ai", world["ai"], world["app"])
        assert [(x.memory_id, x.roles) for x in ai.memories] == [(m.memory_id, ["extraction"])]
        assert ServiceLifecycleService.get_usage(db, "embedding", world["es_free"], world["app"]).memories == []
    finally:
        db.close()


def test_system_embedding_delete_blocked_and_memory_silos_not_nulled(world):  # admin router carry-forward
    import asyncio

    from fastapi import HTTPException
    from routers.internal.admin import delete_system_embedding_service

    db = SessionLocal()
    try:
        sys_es = EmbeddingService(name="sys", provider="OpenAI", app_id=None)
        db.add(sys_es)
        db.commit()
        sys_id = sys_es.service_id
        m = _memory(db, world["app"], sys_id, "m1", scope="open")
        s = _silo(db, m)
        with pytest.raises(HTTPException) as ei:
            asyncio.run(delete_system_embedding_service(sys_id, MagicMock(), db))
        assert ei.value.status_code == 409
        assert db.query(Silo.embedding_service_id).filter_by(silo_id=s.silo_id).scalar() == sys_id
        db.query(Silo).filter_by(silo_id=s.silo_id).delete()
        db.query(Memory).filter_by(memory_id=m.memory_id).delete()
        db.commit()
        asyncio.run(delete_system_embedding_service(sys_id, MagicMock(), db))
        assert db.get(EmbeddingService, sys_id) is None
    finally:
        db.close()


def test_one_purge_budget_per_request_skips_remaining_memories(world):  # R-9: one deadline per request
    import time

    db = SessionLocal()
    try:
        _memory(db, world["app"], world["es"], "m1", scope="open")
        _memory(db, world["app"], world["es"], "m2", scope="open")
        with patch.object(MemoryService, "_purge_in_own_session") as purge:
            with pytest.raises(MemoryPurgeIncompleteError):
                MemoryService.delete_memories_for_app(db, world["app"], time.monotonic() - 1)
            purge.assert_not_called()  # nothing attempted past the deadline
        assert len(MemoryService.list_memories(db, world["app"])) == 2
        MemoryService.delete_memories_for_app(db, world["app"], time.monotonic() + 60)  # retry completes
        assert MemoryService.list_memories(db, world["app"]) == []
    finally:
        db.close()


def test_expired_deadline_fails_silos_without_touching_the_store(world):
    import time

    db = SessionLocal()
    try:
        m = _memory(db, world["app"], world["es"], "m1", scope="open")
        _silo(db, m)
        with patch(STORE, return_value=MagicMock()) as store:
            with pytest.raises(MemoryPurgeIncompleteError):
                MemoryService._purge_in_own_session(m.memory_id, world["app"], deadline=time.monotonic() - 1)
            store.assert_not_called()
        assert _silo_count(db, memory_id=m.memory_id) == 1
    finally:
        db.close()


def test_transfer_apps_invalid_recipient(world):
    from services.app_ownership_errors import TransferRecipientInvalidError

    db = SessionLocal()
    try:
        v = world["victim"]
        m = _memory(db, world["app"], world["es"], "u1")
        _silo(db, m, user_id=v)
        tag = uuid.uuid4().hex[:6]
        own = App(name=f"own-{tag}", slug=f"own-{tag}", owner_id=v, agent_rate_limit=0, max_file_size_mb=10)
        inactive = User(email=f"in-{tag}@x.io", name="i", is_active=False)
        db.add_all([own, inactive])
        db.commit()
        own_id, inactive_id = own.app_id, inactive.user_id

        def deactivate(uid, **kw):
            s = SessionLocal()
            s.query(User).filter_by(user_id=world["owner"]).update({"is_active": False})
            s.commit()
            s.close()

        try:
            with patch(STORE, return_value=MagicMock()):
                with pytest.raises(TransferRecipientInvalidError):  # rejected before any purge
                    UserService.delete_user(db, v, actor_user_id=world["owner"], mode="transfer_apps",
                                            transfer_to_user_id=inactive_id)
                assert _silo_count(db, user_id=v) == 1
                # recipient deactivated while the purge runs -> re-validated after it
                with patch.object(MemoryService, "purge_user_silos", side_effect=deactivate):
                    with pytest.raises(TransferRecipientInvalidError):
                        UserService.delete_user(db, v, actor_user_id=inactive_id, mode="transfer_apps",
                                                transfer_to_user_id=world["owner"])
            db.expire_all()
            assert db.get(User, v) is not None and db.get(App, own_id).owner_id == v
        finally:
            db.rollback()
            db.query(User).filter_by(user_id=world["owner"]).update({"is_active": True})
            db.query(App).filter_by(app_id=own_id).delete()
            db.query(User).filter_by(user_id=inactive_id).delete()
            db.commit()
    finally:
        db.close()


def test_cascade_apps_deletes_memories_of_owned_app(world):
    db = SessionLocal()
    try:
        v = world["victim"]
        tag = uuid.uuid4().hex[:6]
        own = App(name=f"own-{tag}", slug=f"own-{tag}", owner_id=v, agent_rate_limit=0, max_file_size_mb=10)
        db.add(own)
        db.flush()
        es = EmbeddingService(name="oe", provider="OpenAI", app_id=own.app_id)
        db.add(es)
        db.commit()
        own_id = own.app_id
        mo = _memory(db, own_id, es.service_id, "om", scope="open")
        mu = _memory(db, world["app"], world["es"], "um")
        _silo(db, mo)
        _silo(db, mu, user_id=v)
        with patch(STORE, return_value=MagicMock()):
            assert UserService.delete_user(db, v, actor_user_id=world["owner"], mode="cascade_apps") is True
        db.expire_all()
        assert db.get(App, own_id) is None and db.get(User, v) is None
        assert db.query(Silo).filter(Silo.memory_id.in_([mo.memory_id, mu.memory_id])).count() == 0
    finally:
        db.close()


def test_member_removal_keeps_other_apps_and_other_members_pending_rows(world):
    db = SessionLocal()
    try:
        v, o = world["victim"], world["owner"]
        m1 = _memory(db, world["app"], world["es"], "p1", scope="open")
        m2 = _memory(db, world["app2"], world["es2"], "p2", scope="open")
        a1, a2 = _agent(db, world["app"], "a1"), _agent(db, world["app2"], "a2")
        convs = {}
        for key, agent, user in (("v1", a1, v), ("v2", a2, v), ("o1", a1, o)):
            c = Conversation(agent_id=agent.agent_id, user_id=user, session_id=f"s-{uuid.uuid4().hex}")
            db.add(c)
            db.commit()
            convs[key] = c.conversation_id
        for key, mem in (("v1", m1), ("v2", m2), ("o1", m1)):
            db.add(MemoryPendingTurn(conversation_id=convs[key], memory_id=mem.memory_id, user_text=key))
        db.add(AppCollaborator(app_id=world["app"], user_id=v, role=CollaborationRole.EDITOR,
                               status=CollaborationStatus.ACCEPTED))
        db.commit()
        with patch(STORE, return_value=MagicMock()):
            assert AppCollaborationService(db).remove_collaborator(world["app"], v, o) is True
        assert sorted(t.user_text for t in db.query(MemoryPendingTurn).all()
                      if t.memory_id in (m1.memory_id, m2.memory_id)) == ["o1", "v2"]
    finally:
        db.close()


def test_member_removal_aborts_when_a_silo_appears_after_the_purge(world):
    db = SessionLocal()
    try:
        v = world["victim"]
        m = _memory(db, world["app"], world["es"], "u1")
        db.add(AppCollaborator(app_id=world["app"], user_id=v, role=CollaborationRole.EDITOR,
                               status=CollaborationStatus.ACCEPTED))
        db.commit()
        with patch.object(MemoryService, "purge_user_silos",
                          side_effect=lambda uid, **kw: _silo(SessionLocal(), m, user_id=uid)):
            with pytest.raises(MemoryPurgeIncompleteError):
                AppCollaborationService(db).remove_collaborator(world["app"], v, world["owner"])
        assert db.query(AppCollaborator).filter_by(app_id=world["app"], user_id=v).count() == 1
    finally:
        db.close()


def test_used_by_scope_on_system_service(world):
    db = SessionLocal()
    try:
        sys_es = EmbeddingService(name="sys-u", provider="OpenAI", app_id=None)
        db.add(sys_es)
        db.commit()
        sid = sys_es.service_id
        try:
            m1 = _memory(db, world["app"], sid, "s1", scope="open")
            m2 = _memory(db, world["app2"], sid, "s2", scope="open")
            scoped = ServiceLifecycleService.get_usage(db, "embedding", sid, world["app"])
            assert [x.memory_id for x in scoped.memories] == [m1.memory_id]
            platform = ServiceLifecycleService.get_usage(db, "embedding", sid, None)
            assert sorted(x.memory_id for x in platform.memories) == sorted([m1.memory_id, m2.memory_id])
        finally:
            db.query(Memory).filter(Memory.embedding_service_id == sid).delete()
            db.query(EmbeddingService).filter_by(service_id=sid).delete()
            db.commit()
    finally:
        db.close()


def test_router_maps_purge_incomplete_to_503_with_retry_after():
    import asyncio

    from fastapi import HTTPException
    from routers.internal.admin import delete_user

    auth = MagicMock()
    auth.identity.id = "1"
    with patch.object(UserService, "delete_user", side_effect=MemoryPurgeIncompleteError([1])):
        with pytest.raises(HTTPException) as ei:
            asyncio.run(delete_user(user_id=2, auth_context=auth, db=MagicMock(), body=None, mode=None,
                                    transfer_to_user_id=None))
    assert ei.value.status_code == 503 and ei.value.headers == {"Retry-After": "5"}
