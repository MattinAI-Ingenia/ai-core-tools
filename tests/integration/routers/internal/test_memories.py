"""Integration tests for /internal/apps/{app_id}/memories (step_004)."""
import pytest
from sqlalchemy.orm import Session

from models.conversation import Conversation
from models.memory import Memory, MemoryPendingTurn
from models.silo import Silo, SiloType
from services.memory_silo_service import MemorySiloService, PurgeResult
from tests.factories import (
    AgentMemoryFactory,
    AIServiceFactory,
    EmbeddingServiceFactory,
    MemoryFactory,
    configure_factories,
)
from tests.integration.routers.internal._eos_helpers import make_app, past
from tools.memory.settings import get_default_extraction_prompt


def url(app_id, tail=""):
    return f"/internal/apps/{app_id}/memories{tail}"


@pytest.fixture
def emb(db, fake_app):
    configure_factories(db)
    return EmbeddingServiceFactory(app=fake_app)


def payload(emb, **kw):
    base = dict(name="Prefs", scope="user", embedding_service_id=emb.service_id, extraction_prompt="Extract facts.")
    base.update(kw)
    return base


@pytest.fixture
def own_session(db, monkeypatch):
    """The purge session sees the uncommitted test data: same connection, savepoint mode."""
    import services.memory_service as svc
    monkeypatch.setattr(svc, "SessionLocal",
                        lambda: Session(bind=db.get_bind(), join_transaction_mode="create_savepoint"))


def test_default_prompt_and_empty_prompt_422(client, fake_app, owner_headers, emb):
    r = client.get(url(fake_app.app_id, "/default-prompt"), headers=owner_headers)
    assert r.status_code == 200 and r.json()["extraction_prompt"] == get_default_extraction_prompt()
    for bad in ("", "   "):
        r = client.post(url(fake_app.app_id, "/"), json=payload(emb, extraction_prompt=bad), headers=owner_headers)
        assert r.status_code == 422


def test_create_get_list_update(client, db, fake_app, owner_headers, emb):
    r = client.post(url(fake_app.app_id, "/"), json=payload(emb), headers=owner_headers)
    assert r.status_code == 201, r.text
    body = r.json()
    mid = body["memory_id"]
    assert (body["recall_k"], body["context_turns"], body["ai_service_id"], body["agents"]) == (5, 2, None, [])
    configure_factories(db)
    AgentMemoryFactory(memory=db.get(Memory, mid), agent__app=fake_app)
    ai = AIServiceFactory(app=fake_app)
    db.flush()

    listed = client.get(url(fake_app.app_id, "/"), headers=owner_headers).json()
    assert [(m["memory_id"], m["silo_count"], m["agent_count"]) for m in listed] == [(mid, 0, 1)]
    detail = client.get(url(fake_app.app_id, f"/{mid}"), headers=owner_headers).json()
    assert len(detail["agents"]) == 1 and detail["extraction_prompt"] == "Extract facts."

    r = client.put(url(fake_app.app_id, f"/{mid}"), headers=owner_headers,
                   json={"recall_k": 9, "context_turns": 0, "ai_service_id": ai.service_id, "scope": "user"})
    assert r.status_code == 200 and r.json()["recall_k"] == 9 and r.json()["ai_service_id"] == ai.service_id
    r = client.put(url(fake_app.app_id, f"/{mid}"), headers=owner_headers, json={"ai_service_id": None})
    assert r.json()["ai_service_id"] is None and (r.json()["recall_k"], r.json()["context_turns"]) == (9, 0)


def test_duplicate_name_case_insensitive_and_other_app(client, db, fake_app, owner_headers, emb):
    a = url(fake_app.app_id, "/")
    assert client.post(a, json=payload(emb, name="Prefs"), headers=owner_headers).status_code == 201
    assert client.post(a, json=payload(emb, name="PREFS"), headers=owner_headers).status_code == 409
    # same name in another App is fine
    from models.app_collaborator import AppCollaborator, CollaborationRole, CollaborationStatus
    other = make_app(db)
    db.add(AppCollaborator(app_id=other.app_id, user_id=fake_app.owner_id, role=CollaborationRole.OWNER,
                           status=CollaborationStatus.ACCEPTED))
    other_emb = EmbeddingServiceFactory(app=other)
    db.flush()
    r = client.post(url(other.app_id, "/"), json=payload(other_emb, name="Prefs"), headers=owner_headers)
    assert r.status_code == 201, r.text


def test_roles(client, db, fake_app, emb, own_session, app_viewer_headers, app_editor_headers, app_admin_headers):
    memory = MemoryFactory(app=fake_app, embedding_service=emb)
    db.flush()
    mid, a = memory.memory_id, fake_app.app_id
    assert client.get(url(a, "/"), headers=app_viewer_headers).status_code == 200
    assert client.get(url(a, f"/{mid}"), headers=app_viewer_headers).status_code == 200
    assert client.get(url(a, "/default-prompt"), headers=app_viewer_headers).status_code == 200
    assert client.post(url(a, "/"), json=payload(emb), headers=app_viewer_headers).status_code == 403
    assert client.put(url(a, f"/{mid}"), json={"recall_k": 3}, headers=app_viewer_headers).status_code == 403
    assert client.post(url(a, "/"), json=payload(emb, name="E"), headers=app_editor_headers).status_code == 201
    assert client.delete(url(a, f"/{mid}"), headers=app_editor_headers).status_code == 403
    assert client.post(url(a, f"/{mid}/reset"), headers=app_editor_headers).status_code == 403
    assert client.post(url(a, f"/{mid}/reset"), headers=app_admin_headers).status_code == 200
    assert client.delete(url(a, f"/{mid}"), headers=app_admin_headers).status_code == 200


def test_other_app_memory_is_404(client, db, fake_app, owner_headers, own_session):
    other = make_app(db)
    foreign = MemoryFactory(app=other)
    db.flush()
    mid, a = foreign.memory_id, fake_app.app_id
    assert client.get(url(a, f"/{mid}"), headers=owner_headers).status_code == 404
    assert client.put(url(a, f"/{mid}"), json={"recall_k": 3}, headers=owner_headers).status_code == 404
    assert client.delete(url(a, f"/{mid}"), headers=owner_headers).status_code == 404
    assert client.post(url(a, f"/{mid}/reset"), headers=owner_headers).status_code == 404
    assert db.get(Memory, mid) is not None


def test_immutable_fields(client, db, fake_app, owner_headers, emb):
    memory = MemoryFactory(app=fake_app, embedding_service=emb, scope="user")
    other_emb = EmbeddingServiceFactory(app=fake_app)
    db.flush()
    u = url(fake_app.app_id, f"/{memory.memory_id}")
    for change in ({"scope": "open"}, {"vector_db_type": "QDRANT"}, {"embedding_service_id": other_emb.service_id}):
        assert client.put(u, json=change, headers=owner_headers).status_code == 400
    r = client.put(u, json={"scope": "user", "vector_db_type": "PGVECTOR",
                            "embedding_service_id": emb.service_id, "name": "Renamed"}, headers=owner_headers)
    assert r.status_code == 200 and r.json()["name"] == "Renamed"


def test_service_ownership_and_retired(client, db, fake_app, owner_headers, emb):
    other = make_app(db)
    foreign_ai = AIServiceFactory(app=other)
    retired_ai = AIServiceFactory(app=fake_app, end_of_service_at=past())
    retired_emb = EmbeddingServiceFactory(app=fake_app, end_of_service_at=past())
    foreign_emb = EmbeddingServiceFactory(app=other)
    db.flush()
    a = url(fake_app.app_id, "/")
    for bad in (payload(emb, ai_service_id=foreign_ai.service_id), payload(emb, ai_service_id=retired_ai.service_id),
                payload(retired_emb), payload(foreign_emb)):
        assert client.post(a, json=bad, headers=owner_headers).status_code == 400
    memory = MemoryFactory(app=fake_app, embedding_service=emb)
    db.flush()
    u = url(fake_app.app_id, f"/{memory.memory_id}")
    assert client.put(u, json={"ai_service_id": retired_ai.service_id}, headers=owner_headers).status_code == 400
    # a retired service that is already selected can be kept
    memory.ai_service_id = retired_ai.service_id
    db.flush()
    r = client.put(u, json={"ai_service_id": retired_ai.service_id, "recall_k": 2}, headers=owner_headers)
    assert r.status_code == 200


def _memory_with_silo(db, app, emb):
    memory = MemoryFactory(app=app, embedding_service=emb)
    db.flush()
    silo = Silo(name="s", app_id=app.app_id, silo_type=SiloType.MEMORY.value, memory_id=memory.memory_id,
                external_id="a" * 64, embedding_service_id=emb.service_id)
    db.add(silo)
    db.flush()
    return memory, silo


def test_delete_purges_silos_then_404(client, db, fake_app, owner_headers, emb, own_session):
    memory, silo = _memory_with_silo(db, fake_app, emb)
    AgentMemoryFactory(memory=memory, agent__app=fake_app)
    db.flush()
    mid, sid = memory.memory_id, silo.silo_id
    u = url(fake_app.app_id, f"/{mid}")
    assert client.delete(u, headers=owner_headers).status_code == 200
    db.expire_all()
    assert db.get(Memory, mid) is None and db.get(Silo, sid) is None
    assert client.delete(u, headers=owner_headers).status_code == 404


def test_delete_incomplete_purge_503_then_retry(client, db, fake_app, owner_headers, emb, own_session, monkeypatch):
    memory, silo = _memory_with_silo(db, fake_app, emb)
    AgentMemoryFactory(memory=memory, agent__app=fake_app)
    db.flush()
    mid, sid = memory.memory_id, silo.silo_id
    real = MemorySiloService.delete_memory_silos
    monkeypatch.setattr(MemorySiloService, "delete_memory_silos", lambda d, m, deadline=None: PurgeResult(failed_ids=[sid]))
    r = client.delete(url(fake_app.app_id, f"/{mid}"), headers=owner_headers)
    assert r.status_code == 503 and r.headers["Retry-After"] == "5"
    assert db.get(Memory, mid) is not None
    assert client.get(url(fake_app.app_id, f"/{mid}"), headers=owner_headers).json()["agent_count"] == 0
    monkeypatch.setattr(MemorySiloService, "delete_memory_silos", real)
    assert client.delete(url(fake_app.app_id, f"/{mid}"), headers=owner_headers).status_code == 200
    db.expire_all()
    assert db.get(Memory, mid) is None and db.get(Silo, sid) is None


def test_delete_late_silo_integrity_error_is_503(client, db, fake_app, owner_headers, emb, own_session, monkeypatch):
    memory, _silo = _memory_with_silo(db, fake_app, emb)
    # purge "completes" but a silo row is still there: the Memory DELETE hits the NO ACTION FK
    monkeypatch.setattr(MemorySiloService, "delete_memory_silos", lambda d, m, deadline=None: PurgeResult())
    r = client.delete(url(fake_app.app_id, f"/{memory.memory_id}"), headers=owner_headers)
    assert r.status_code == 503 and r.headers["Retry-After"] == "5"


def test_reset_keeps_memory_and_associations(client, db, fake_app, owner_headers, emb, own_session):
    memory, _silo = _memory_with_silo(db, fake_app, emb)
    AgentMemoryFactory(memory=memory, agent__app=fake_app)
    db.flush()
    mid = memory.memory_id
    r = client.post(url(fake_app.app_id, f"/{mid}/reset"), headers=owner_headers)
    assert r.status_code == 200, r.text
    detail = client.get(url(fake_app.app_id, f"/{mid}"), headers=owner_headers).json()
    assert detail["agent_count"] == 1


def test_create_lost_name_race_is_409_and_session_usable(client, db, fake_app, owner_headers, emb, monkeypatch):
    from services.memory_service import MemoryService
    a = url(fake_app.app_id, "/")
    assert client.post(a, json=payload(emb, name="Race"), headers=owner_headers).status_code == 201
    monkeypatch.setattr(MemoryService, "_name_taken", staticmethod(lambda *args, **kw: False))
    assert client.post(a, json=payload(emb, name="RACE"), headers=owner_headers).status_code == 409
    assert client.get(a, headers=owner_headers).status_code == 200


def test_delete_removes_pending_turns(client, db, fake_app, owner_headers, emb, own_session):
    link = AgentMemoryFactory(memory=MemoryFactory(app=fake_app, embedding_service=emb), agent__app=fake_app)
    db.flush()
    conv = Conversation(agent_id=link.agent_id, session_id="pending-turn-test")
    db.add(conv)
    db.flush()
    mid = link.memory_id
    db.add(MemoryPendingTurn(conversation_id=conv.conversation_id, memory_id=mid, user_text="hi"))
    db.flush()
    assert client.delete(url(fake_app.app_id, f"/{mid}"), headers=owner_headers).status_code == 200
    assert db.query(MemoryPendingTurn).filter(MemoryPendingTurn.memory_id == mid).count() == 0


@pytest.mark.parametrize("blank", [None, "   "])
def test_blank_description_rejected_while_a_link_relies_on_it(client, db, fake_app, owner_headers, emb, blank):
    memory = MemoryFactory(app=fake_app, embedding_service=emb, description="default text")
    link = AgentMemoryFactory(memory=memory, agent__app=fake_app, description="")
    db.flush()
    mid = memory.memory_id
    u = url(fake_app.app_id, f"/{mid}")
    assert client.put(u, headers=owner_headers, json={"description": blank}).status_code == 422
    db.expire_all()
    assert db.get(Memory, mid).description == "default text"
    link.description = "own override"
    db.flush()
    assert client.put(u, headers=owner_headers, json={"description": blank}).status_code == 200
    db.expire_all()
    assert db.get(Memory, mid).description is None


def _listed_access(client, app_id, headers):
    return {m["memory_id"]: m["default_access"] for m in client.get(url(app_id, "/"), headers=headers).json()}


def test_create_default_access(client, db, fake_app, owner_headers, emb):  # AC-5
    a = url(fake_app.app_id, "/")
    r = client.post(a, json=payload(emb, name="A"), headers=owner_headers)
    assert r.status_code == 201 and r.json()["default_access"] == "read_write"
    r = client.post(a, json=payload(emb, name="B", default_access="write"), headers=owner_headers)
    assert r.status_code == 201 and r.json()["default_access"] == "write"
    before = _listed_access(client, fake_app.app_id, owner_headers)
    r = client.post(a, json=payload(emb, name="C", default_access="none"), headers=owner_headers)
    assert r.status_code == 422
    assert _listed_access(client, fake_app.app_id, owner_headers) == before and len(before) == 2


def test_update_default_access_omitted_or_null_is_unchanged(client, db, fake_app, owner_headers, emb):  # AC-5
    memory = MemoryFactory(app=fake_app, embedding_service=emb, default_access="write")
    db.flush()
    u = url(fake_app.app_id, f"/{memory.memory_id}")
    for body in ({"recall_k": 3}, {"default_access": None}):
        r = client.put(u, json=body, headers=owner_headers)
        assert r.status_code == 200 and r.json()["default_access"] == "write"
    db.expire_all()
    assert db.get(Memory, memory.memory_id).default_access == "write"


def test_list_and_detail_expose_access(client, db, fake_app, owner_headers, emb):  # AC-6
    memory = MemoryFactory(app=fake_app, embedding_service=emb, default_access="write")
    inherit = AgentMemoryFactory(memory=memory, agent__app=fake_app, access=None)
    explicit = AgentMemoryFactory(memory=memory, agent__app=fake_app, access="read")
    db.flush()
    mid, a = memory.memory_id, fake_app.app_id
    assert _listed_access(client, a, owner_headers) == {mid: "write"}

    def links(expected_default):
        detail = client.get(url(a, f"/{mid}"), headers=owner_headers).json()
        assert detail["default_access"] == expected_default
        return {x["agent_id"]: (x["access"], x["effective_access"]) for x in detail["agents"]}

    assert links("write") == {inherit.agent_id: (None, "write"), explicit.agent_id: ("read", "read")}
    r = client.put(url(a, f"/{mid}"), json={"default_access": "read_write"}, headers=owner_headers)
    assert r.status_code == 200
    assert links("read_write") == {inherit.agent_id: (None, "read_write"), explicit.agent_id: ("read", "read")}


def test_roles_default_access(client, db, fake_app, emb, own_session, app_viewer_headers, app_editor_headers):  # AC-9
    memory = MemoryFactory(app=fake_app, embedding_service=emb, default_access="read_write")
    db.flush()
    u = url(fake_app.app_id, f"/{memory.memory_id}")
    assert client.put(u, json={"default_access": "read"}, headers=app_viewer_headers).status_code == 403
    db.expire_all()
    assert db.get(Memory, memory.memory_id).default_access == "read_write"
    assert client.put(u, json={"default_access": "read"}, headers=app_editor_headers).status_code == 200
    db.expire_all()
    assert db.get(Memory, memory.memory_id).default_access == "read"


def test_description_rule_follows_effective_read(client, db, fake_app, owner_headers, emb):  # AC-23
    ok = MemoryFactory(app=fake_app, embedding_service=emb, description="text", default_access="write")
    AgentMemoryFactory(memory=ok, agent__app=fake_app, description="", access=None)
    bad = MemoryFactory(app=fake_app, embedding_service=emb, description=None, default_access="write")
    AgentMemoryFactory(memory=bad, agent__app=fake_app, description="", access=None)
    db.flush()
    a = fake_app.app_id
    assert client.put(url(a, f"/{ok.memory_id}"), json={"description": ""}, headers=owner_headers).status_code == 200
    db.expire_all()
    assert db.get(Memory, ok.memory_id).description is None
    r = client.put(url(a, f"/{bad.memory_id}"), json={"default_access": "read_write"}, headers=owner_headers)
    assert r.status_code == 422
    db.expire_all()
    assert db.get(Memory, bad.memory_id).default_access == "write" and db.get(Memory, bad.memory_id).description is None


def _lock_timeout():
    from sqlalchemy.exc import OperationalError

    class Orig(Exception):
        pgcode = "55P03"

    return OperationalError("DELETE", {}, Orig("lock timeout"))


def test_update_lock_timeout_is_503(client, db, fake_app, owner_headers, emb, monkeypatch):  # AC-20
    from repositories.memory_repository import MemoryRepository

    def boom(*args, **kw):
        raise _lock_timeout()

    monkeypatch.setattr(MemoryRepository, "delete_pending_for_inheriting_links", staticmethod(boom))
    memory = MemoryFactory(app=fake_app, embedding_service=emb, default_access="read_write")
    db.flush()
    r = client.put(url(fake_app.app_id, f"/{memory.memory_id}"), json={"default_access": "read"}, headers=owner_headers)
    assert r.status_code == 503 and r.headers["Retry-After"] == "5"


# ---- per-memory fact cap (step_007) ----------------------------------------------------------------------------

def _cap_of(client, a, mid, headers):
    b = client.get(url(a, f"/{mid}"), headers=headers).json()
    return b["max_facts"], b["cap_strategy"]


def test_create_cap_fields(client, db, fake_app, owner_headers, emb):  # AC-4
    a = url(fake_app.app_id, "/")
    r = client.post(a, json=payload(emb), headers=owner_headers)
    assert r.status_code == 201 and (r.json()["max_facts"], r.json()["cap_strategy"]) == (None, "oldest")
    r = client.post(a, json=payload(emb, name="Capped", max_facts=10, cap_strategy="least_recalled"), headers=owner_headers)
    assert r.status_code == 201 and (r.json()["max_facts"], r.json()["cap_strategy"]) == (10, "least_recalled")
    r = client.post(a, json=payload(emb, name="Useful", max_facts=100, cap_strategy="least_useful"), headers=owner_headers)
    assert r.status_code == 201 and (r.json()["max_facts"], r.json()["cap_strategy"]) == (100, "least_useful")
    before = client.get(a, headers=owner_headers).json()
    for i, bad in enumerate(({"max_facts": 9}, {"max_facts": 1001}, {"cap_strategy": "lru"},
                                {"cap_strategy": "merge_oldest"}, {"cap_strategy": "llm_forget"})):
        r = client.post(a, json=payload(emb, name=f"Bad{i}", **bad), headers=owner_headers)
        assert r.status_code == 422
    assert client.get(a, headers=owner_headers).json() == before
    by_name = {m["name"]: m for m in before}
    assert (by_name["Capped"]["max_facts"], by_name["Capped"]["cap_strategy"]) == (10, "least_recalled")
    assert (by_name["Prefs"]["max_facts"], by_name["Prefs"]["cap_strategy"]) == (None, "oldest")
    mid = by_name["Capped"]["memory_id"]
    assert _cap_of(client, fake_app.app_id, mid, owner_headers) == (10, "least_recalled")


def test_update_cap_fields(client, db, fake_app, owner_headers, emb):  # AC-5
    a = fake_app.app_id
    mid = client.post(url(a, "/"), json=payload(emb, max_facts=50, cap_strategy="least_useful"),
                      headers=owner_headers).json()["memory_id"]
    put = lambda body: client.put(url(a, f"/{mid}"), json=body, headers=owner_headers)  # noqa: E731
    assert put({"recall_k": 7}).status_code == 200 and _cap_of(client, a, mid, owner_headers) == (50, "least_useful")
    assert put({"cap_strategy": None}).status_code == 200 and _cap_of(client, a, mid, owner_headers) == (50, "least_useful")
    assert put({"max_facts": 1001}).status_code == 422 and _cap_of(client, a, mid, owner_headers) == (50, "least_useful")
    for old in ("merge_oldest", "llm_forget"):
        assert put({"cap_strategy": old}).status_code == 422 and _cap_of(client, a, mid, owner_headers) == (50, "least_useful")
    r = put({"max_facts": None})
    assert r.status_code == 200 and (r.json()["max_facts"], r.json()["cap_strategy"]) == (None, "least_useful")
    assert _cap_of(client, a, mid, owner_headers) == (None, "least_useful")


CAP_MSG = "Only administrators can enable or lower the fact cap"


def _create_ids(client, a, headers):
    return [m["memory_id"] for m in client.get(url(a, "/"), headers=headers).json()]


def test_create_with_cap_roles(client, db, fake_app, emb, request, owner_headers, admin_headers):  # AC-22
    a = fake_app.app_id
    editor = request.getfixturevalue("app_editor_headers")
    admin = request.getfixturevalue("app_admin_headers")
    for i, extra in enumerate(({"max_facts": None}, {}, {"max_facts": None, "cap_strategy": "least_useful"})):
        r = client.post(url(a, "/"), json=payload(emb, name=f"E{i}", **extra), headers=editor)
        assert r.status_code == 201, r.text
    before = _create_ids(client, a, owner_headers)
    r = client.post(url(a, "/"), json=payload(emb, name="Capped", max_facts=100), headers=editor)
    assert r.status_code == 403 and r.json()["detail"] == CAP_MSG
    assert _create_ids(client, a, owner_headers) == before
    for i, h in enumerate((admin, owner_headers)):
        r = client.post(url(a, "/"), json=payload(emb, name=f"C{i}", max_facts=100, cap_strategy="least_useful"), headers=h)
        assert r.status_code == 201 and (r.json()["max_facts"], r.json()["cap_strategy"]) == (100, "least_useful"), r.text
    # a non-member OMNIADMIN gets no App role on any memory route (no bypass)
    r = client.post(url(a, "/"), json=payload(emb, name="Omni", max_facts=100), headers=admin_headers)
    assert r.status_code == 403


@pytest.mark.parametrize("role,stored,body,status", [
    ("editor", None, {"max_facts": 100}, 403),
    ("editor", 100, {"max_facts": 50}, 403),
    ("editor", 100, {"max_facts": 100}, 200),
    ("editor", 100, {"max_facts": 200}, 200),
    ("editor", 100, {"max_facts": None}, 200),
    ("editor", None, {"max_facts": None}, 200),
    ("editor", 100, {"recall_k": 7}, 200),
    ("editor", 100, {"cap_strategy": "least_recalled"}, 200),
    ("editor", 100, {"max_facts": 100, "recall_k": 6}, 200),
    ("admin", None, {"max_facts": 100}, 200),
    ("admin", 100, {"max_facts": 50}, 200),
    ("viewer", 100, {"max_facts": 200}, 403),
])  # AC-23
def test_update_cap_roles(client, db, fake_app, emb, request, owner_headers, role, stored, body, status):
    a = fake_app.app_id
    mid = client.post(url(a, "/"), json=payload(emb, max_facts=stored), headers=owner_headers).json()["memory_id"]
    before = client.get(url(a, f"/{mid}"), headers=owner_headers).json()
    h = request.getfixturevalue(f"app_{role}_headers")
    r = client.put(url(a, f"/{mid}"), json=body, headers=h)
    assert r.status_code == status, r.text
    after = client.get(url(a, f"/{mid}"), headers=owner_headers).json()
    if status == 403:
        assert after == before
        if role != "viewer":
            assert r.json()["detail"] == CAP_MSG
    else:
        for k, v in body.items():
            assert after[k] == v


def test_update_cap_denied_is_atomic_and_404_comes_first(client, db, fake_app, emb, owner_headers,
                                                         app_editor_headers):  # AC-24
    a = fake_app.app_id
    mid = client.post(url(a, "/"), json=payload(emb, max_facts=100), headers=owner_headers).json()["memory_id"]
    r = client.put(url(a, f"/{mid}"), json={"name": "nuevo", "max_facts": 50}, headers=app_editor_headers)
    assert r.status_code == 403
    after = client.get(url(a, f"/{mid}"), headers=owner_headers).json()
    assert (after["name"], after["max_facts"]) == ("Prefs", 100)
    r = client.put(url(a, "/999999"), json={"max_facts": 100}, headers=app_editor_headers)
    assert r.status_code == 404
