"""Agent-memory association, ``memory_enabled`` flag and ``memory_excluded`` exposure (AC-8, AC-31, AC-41)."""
from datetime import datetime, timezone

import pytest

from models.agent import AGENT_KIND_INTERNAL_CHAT, Agent
from models.conversation import Conversation
from models.memory import AgentMemory, Memory, MemoryPendingTurn
from tools.memory_tools import effective_description
from tests.factories import (
    AgentFactory, AIServiceFactory, AppFactory, EmbeddingServiceFactory, MemoryFactory, UserFactory,
    configure_factories,
)
from tests.integration.routers.internal._eos_helpers import headers_for


@pytest.fixture
def scene(db):
    configure_factories(db)
    owner = UserFactory()
    app = AppFactory(owner=owner)
    other_app = AppFactory(owner=owner)
    emb = EmbeddingServiceFactory(app=app)
    other_emb = EmbeddingServiceFactory(app=other_app)
    ai = AIServiceFactory(app=app)
    db.flush()
    m1 = MemoryFactory(app=app, embedding_service=emb, name="alpha", scope="user")
    m2 = MemoryFactory(app=app, embedding_service=emb, name="beta", scope="open")
    foreign = MemoryFactory(app=other_app, embedding_service=other_emb)
    agent = AgentFactory(app=app, ai_service=ai)
    db.flush()
    out = dict(app=app.app_id, agent=agent.agent_id, ai=ai.service_id, m1=m1.memory_id, m2=m2.memory_id,
               foreign=foreign.memory_id, owner_id=owner.user_id, headers=headers_for(owner))
    db.commit()
    return out


def _url(s, agent=None):
    return f"/internal/apps/{s['app']}/agents/{agent if agent is not None else s['agent']}"


def _body(s, **extra):
    return {"name": "agent", "type": "agent", "description": "d", "system_prompt": "p",
            "service_id": s["ai"], **extra}


def _assocs(db, agent_id):
    db.expire_all()
    return {a.memory_id: a.description for a in db.query(AgentMemory).filter_by(agent_id=agent_id)}


def test_save_and_detail_roundtrip(client, db, scene):
    s = scene
    resp = client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "  user facts  "},
                     {"memory_id": s["m2"], "description": "shared"}]))
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert {m["memory_id"]: m["description"] for m in body["memories"]} == {s["m1"]: "user facts", s["m2"]: "shared"}
    assert body["memory_enabled"] is True
    assert body["available_memories"] == [
        {"memory_id": s["m1"], "name": "alpha", "scope": "user", "description": "A test memory",
         "recall_k": 5, "write_every_n_turns": 5, "default_access": "read_write",
         "idle_flush_hours": 1, "context_retention_days": 7},
        {"memory_id": s["m2"], "name": "beta", "scope": "open", "description": "A test memory",
         "recall_k": 5, "write_every_n_turns": 5, "default_access": "read_write",
         "idle_flush_hours": 1, "context_retention_days": 7},
    ]
    assert client.get(_url(s), headers=s["headers"]).json()["memories"] == body["memories"]


def test_invalid_selection_is_400_and_changes_nothing(client, db, scene):
    s = scene
    client.post(_url(s), headers=s["headers"], json=_body(s, memories=[{"memory_id": s["m1"], "description": "a"}]))
    for bad in (s["foreign"], 999999):
        resp = client.post(_url(s), headers=s["headers"], json=_body(
            s, name="renamed", memories=[{"memory_id": s["m2"], "description": "b"},
                                         {"memory_id": bad, "description": "c"}]))
        assert resp.status_code == 400, resp.text
    assert _assocs(db, s["agent"]) == {s["m1"]: "a"}
    assert db.get(Agent, s["agent"]).name != "renamed"


@pytest.mark.parametrize("memory_desc", [None, "   "])
def test_blank_link_and_blank_memory_description_is_422(client, db, scene, memory_desc):
    s = scene
    db.get(Memory, s["m1"]).description = memory_desc
    db.commit()
    for desc in ("", "   "):
        resp = client.post(_url(s), headers=s["headers"], json=_body(
            s, memories=[{"memory_id": s["m1"], "description": desc}]))
        assert resp.status_code == 422
    assert _assocs(db, s["agent"]) == {}


def test_one_unresolvable_link_rejects_the_whole_save(client, db, scene):
    s = scene
    db.get(Memory, s["m1"]).description = None
    db.commit()
    resp = client.post(_url(s), headers=s["headers"], json=_body(
        s, name="renamed", memories=[{"memory_id": s["m2"], "description": "ok"},
                                     {"memory_id": s["m1"], "description": ""}]))
    assert resp.status_code == 422
    assert _assocs(db, s["agent"]) == {}
    db.expire_all()
    assert db.get(Agent, s["agent"]).name != "renamed"


def test_blank_link_uses_memory_description(client, db, scene):
    """AC-57: a link without override is accepted and the recall tool carries the memory description."""
    s = scene
    resp = client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": ""}]))
    assert resp.status_code == 200
    assert _assocs(db, s["agent"]) == {s["m1"]: ""}
    memory = db.get(Memory, s["m1"])
    assert memory.description  # factory default
    assert effective_description("", memory.description) == memory.description
    avail = {m["memory_id"]: m for m in client.get(_url(s), headers=s["headers"]).json()["available_memories"]}
    assert avail[s["m1"]]["description"] == memory.description


def test_flag_off_keeps_associations_and_partial_update_keeps_flag(client, db, scene):
    s = scene
    client.post(_url(s), headers=s["headers"], json=_body(s, memories=[{"memory_id": s["m1"], "description": "a"}]))
    off = client.post(_url(s), headers=s["headers"], json=_body(s, memory_enabled=False))
    assert off.status_code == 200 and off.json()["memory_enabled"] is False
    assert len(off.json()["memories"]) == 1  # memories omitted -> untouched
    again = client.post(_url(s), headers=s["headers"], json=_body(s, description="changed"))
    assert again.json()["memory_enabled"] is False
    assert _assocs(db, s["agent"]) == {s["m1"]: "a"}
    on = client.post(_url(s), headers=s["headers"], json=_body(s, memory_enabled=True, memories=[]))
    assert on.json()["memory_enabled"] is True and on.json()["memories"] == []


def test_unlink_deletes_pending_turns_of_that_memory_only(client, db, scene):
    s = scene
    client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "a"}, {"memory_id": s["m2"], "description": "b"}]))
    conv = Conversation(agent_id=s["agent"], user_id=s["owner_id"], session_id="sess-mem-1")
    db.add(conv)
    db.flush()
    for mid in (s["m1"], s["m2"]):
        db.add(MemoryPendingTurn(conversation_id=conv.conversation_id, memory_id=mid, user_text="hi"))
    db.commit()
    resp = client.post(_url(s), headers=s["headers"], json=_body(s, memories=[{"memory_id": s["m2"], "description": "b2"}]))
    assert resp.status_code == 200
    assert _assocs(db, s["agent"]) == {s["m2"]: "b2"}
    db.expire_all()
    assert [p.memory_id for p in db.query(MemoryPendingTurn)] == [s["m2"]]


def test_internal_chat_agent_cannot_be_linked(client, db, scene):
    from schemas.agent_schemas import AgentMemoryRef
    from services.agent_service import AgentService

    s = scene
    hidden = Agent(name="__internal_chat__", app_id=s["app"], kind=AGENT_KIND_INTERNAL_CHAT)
    db.add(hidden)
    db.commit()
    resp = client.post(_url(s, hidden.agent_id), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "a"}]))
    assert resp.status_code == 404
    with pytest.raises(ValueError):
        AgentService().update_agent_memories(db, hidden.agent_id, {s["m1"]: AgentMemoryRef(memory_id=s["m1"], description="a")})
    assert _assocs(db, hidden.agent_id) == {}


def test_conversation_exposes_memory_excluded(client, db, scene):
    s = scene
    conv = Conversation(agent_id=s["agent"], user_id=s["owner_id"], session_id="sess-mem-2", memory_excluded=True)
    db.add(conv)
    db.commit()
    got = client.get(f"/internal/conversations/{conv.conversation_id}", headers=s["headers"])
    assert got.status_code == 200, got.text
    assert got.json()["memory_excluded"] is True


def test_conversation_exposes_memory_updated_at(client, db, scene):
    s = scene
    stamp = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    conv = Conversation(agent_id=s["agent"], user_id=s["owner_id"], session_id="sess-mem-3", memory_updated_at=stamp)
    db.add(conv)
    db.commit()
    got = client.get(f"/internal/conversations/{conv.conversation_id}", headers=s["headers"])
    assert got.status_code == 200, got.text
    assert datetime.fromisoformat(got.json()["memory_updated_at"].replace("Z", "+00:00")) == stamp


def test_unlink_keeps_other_agents_pending_turns(client, db, scene):
    s = scene
    agent_b = AgentFactory(app=db.get(Agent, s["agent"]).app)
    db.flush()
    b_id = agent_b.agent_id
    db.add(AgentMemory(agent_id=b_id, memory_id=s["m1"], description="b"))
    client.post(_url(s), headers=s["headers"], json=_body(s, memories=[{"memory_id": s["m1"], "description": "a"}]))
    convs = []
    for aid, sess in ((s["agent"], "sess-a"), (b_id, "sess-b")):
        c = Conversation(agent_id=aid, user_id=s["owner_id"], session_id=sess)
        db.add(c)
        convs.append(c)
    db.flush()
    for c in convs:
        db.add(MemoryPendingTurn(conversation_id=c.conversation_id, memory_id=s["m1"], user_text="hi"))
    db.commit()
    assert client.post(_url(s), headers=s["headers"], json=_body(s, memories=[])).status_code == 200
    db.expire_all()
    assert [p.conversation_id for p in db.query(MemoryPendingTurn)] == [convs[1].conversation_id]


def test_duplicate_memory_id_last_description_wins(client, db, scene):
    s = scene
    resp = client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "first"}, {"memory_id": s["m1"], "description": "last"}]))
    assert resp.status_code == 200, resp.text
    assert _assocs(db, s["agent"]) == {s["m1"]: "last"}


def test_per_agent_overrides_roundtrip_and_validation(client, db, scene):  # per-link recall_k / write_every_n_turns
    s = scene
    resp = client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "a", "recall_k": 9, "write_every_n_turns": 2},
                     {"memory_id": s["m2"], "description": "b"}]))  # no overrides -> inherit (null)
    assert resp.status_code == 200, resp.text
    body = {m["memory_id"]: m for m in resp.json()["memories"]}
    assert body[s["m1"]]["recall_k"] == 9 and body[s["m1"]]["write_every_n_turns"] == 2
    assert body[s["m2"]]["recall_k"] is None and body[s["m2"]]["write_every_n_turns"] is None
    # out of range -> 422, nothing saved
    for bad in ({"recall_k": 0}, {"recall_k": 21}, {"write_every_n_turns": 0}, {"write_every_n_turns": 101}):
        r = client.post(_url(s), headers=s["headers"], json=_body(
            s, memories=[{"memory_id": s["m1"], "description": "a", **bad}]))
        assert r.status_code == 422, r.text
    # clearing the overrides inherits again
    resp = client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "a", "recall_k": None, "write_every_n_turns": None}]))
    assert resp.status_code == 200, resp.text
    body = {m["memory_id"]: m for m in resp.json()["memories"]}
    assert body[s["m1"]]["recall_k"] is None and body[s["m1"]]["write_every_n_turns"] is None


def _access(db, agent_id):
    db.expire_all()
    return {a.memory_id: a.access for a in db.query(AgentMemory).filter_by(agent_id=agent_id)}


def test_link_access_roundtrip_and_validation(client, db, scene):  # AC-7
    s = scene
    resp = client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "x", "access": "read"},
                     {"memory_id": s["m2"], "description": "y"}]))
    assert resp.status_code == 200, resp.text
    assert _access(db, s["agent"]) == {s["m1"]: "read", s["m2"]: None}
    got = client.get(_url(s), headers=s["headers"]).json()
    assert {m["memory_id"]: m["access"] for m in got["memories"]} == {s["m1"]: "read", s["m2"]: None}
    assert {m["memory_id"]: m["default_access"] for m in got["available_memories"]} == {
        s["m1"]: "read_write", s["m2"]: "read_write"}
    client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "x", "access": None}]))
    assert _access(db, s["agent"]) == {s["m1"]: None}
    client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "x", "access": "write"}]))
    resp = client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m2"], "description": "y", "access": "rw"}]))
    assert resp.status_code == 422
    assert _access(db, s["agent"]) == {s["m1"]: "write"}


def test_write_only_link_on_agent_without_memory(client, db, scene):  # AC-8
    s = scene
    resp = client.post(_url(s), headers=s["headers"], json=_body(
        s, has_memory=False, memories=[{"memory_id": s["m1"], "description": "x", "access": "write"}]))
    assert resp.status_code == 200, resp.text
    assert _access(db, s["agent"]) == {s["m1"]: "write"}


def test_roles_link_access(client, db, fake_app, app_viewer_headers, app_editor_headers):  # AC-9
    configure_factories(db)
    ai = AIServiceFactory(app=fake_app)
    agent = AgentFactory(app=fake_app, ai_service=ai)
    memory = MemoryFactory(app=fake_app, embedding_service=EmbeddingServiceFactory(app=fake_app))
    db.flush()
    s = dict(app=fake_app.app_id, agent=agent.agent_id, ai=ai.service_id)
    body = _body(s, memories=[{"memory_id": memory.memory_id, "description": "x", "access": "read"}])
    assert client.post(_url(s), headers=app_viewer_headers, json=body).status_code == 403
    assert _access(db, agent.agent_id) == {}
    assert client.post(_url(s), headers=app_editor_headers, json=body).status_code == 200
    assert _access(db, agent.agent_id) == {memory.memory_id: "read"}


def test_description_required_only_with_effective_read(client, db, scene):  # AC-22
    s = scene
    db.get(Memory, s["m1"]).description = None
    db.commit()
    link = {"memory_id": s["m1"], "description": ""}
    ok = client.post(_url(s), headers=s["headers"], json=_body(s, memories=[{**link, "access": "write"}]))
    assert ok.status_code == 200, ok.text
    for extra in ({"access": "read"}, {}):
        r = client.post(_url(s), headers=s["headers"], json=_body(s, memories=[{**link, **extra}]))
        assert r.status_code == 422
        assert _access(db, s["agent"]) == {s["m1"]: "write"}


def _link_timers(db, agent_id):
    db.expire_all()
    return {a.memory_id: (a.idle_flush_hours, a.context_retention_days)
            for a in db.query(AgentMemory).filter_by(agent_id=agent_id)}


def test_link_timers_roundtrip_and_validation(client, db, scene):  # AC-5
    s = scene
    db.get(Memory, s["m2"]).idle_flush_hours = 4
    db.get(Memory, s["m2"]).context_retention_days = 60
    db.commit()
    resp = client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "a", "idle_flush_hours": 0, "context_retention_days": 30},
                     {"memory_id": s["m2"], "description": "b"}]))
    assert resp.status_code == 200, resp.text
    assert _link_timers(db, s["agent"]) == {s["m1"]: (0, 30), s["m2"]: (None, None)}
    got = client.get(_url(s), headers=s["headers"]).json()
    assert {m["memory_id"]: (m["idle_flush_hours"], m["context_retention_days"]) for m in got["memories"]} == {
        s["m1"]: (0, 30), s["m2"]: (None, None)}
    assert {m["memory_id"]: (m["idle_flush_hours"], m["context_retention_days"])
            for m in got["available_memories"]} == {s["m1"]: (1, 7), s["m2"]: (4, 60)}
    # explicit null inherits again
    resp = client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "a", "idle_flush_hours": None,
                      "context_retention_days": None}]))
    assert resp.status_code == 200 and _link_timers(db, s["agent"]) == {s["m1"]: (None, None)}
    for bad in ({"idle_flush_hours": 49}, {"context_retention_days": 2}):
        r = client.post(_url(s), headers=s["headers"], json=_body(
            s, memories=[{"memory_id": s["m2"], "description": "b", **bad}]))
        assert r.status_code == 422, r.text
    assert _link_timers(db, s["agent"]) == {s["m1"]: (None, None)}


def test_roles_link_timers(client, db, fake_app, app_viewer_headers, app_editor_headers):  # AC-6 (agent)
    configure_factories(db)
    ai = AIServiceFactory(app=fake_app)
    agent = AgentFactory(app=fake_app, ai_service=ai)
    memory = MemoryFactory(app=fake_app, embedding_service=EmbeddingServiceFactory(app=fake_app))
    db.flush()
    s = dict(app=fake_app.app_id, agent=agent.agent_id, ai=ai.service_id)
    body = _body(s, memories=[{"memory_id": memory.memory_id, "description": "x", "idle_flush_hours": 0,
                               "context_retention_days": 30}])
    assert client.post(_url(s), headers=app_viewer_headers, json=body).status_code == 403
    assert _link_timers(db, agent.agent_id) == {}
    assert client.post(_url(s), headers=app_editor_headers, json=body).status_code == 200
    assert _link_timers(db, agent.agent_id) == {memory.memory_id: (0, 30)}


def test_lost_write_lock_timeout_is_503(client, db, scene, monkeypatch):  # AC-20
    from sqlalchemy.exc import OperationalError
    from repositories.memory_repository import MemoryRepository

    class Orig(Exception):
        pgcode = "55P03"

    def boom(*args, **kw):
        raise OperationalError("DELETE", {}, Orig("lock timeout"))

    s = scene
    assert client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "x", "access": "read_write"}])).status_code == 200
    monkeypatch.setattr(MemoryRepository, "delete_pending_for_agent_memories", staticmethod(boom))
    r = client.post(_url(s), headers=s["headers"], json=_body(
        s, memories=[{"memory_id": s["m1"], "description": "x", "access": "read"}]))
    assert r.status_code == 503 and r.headers["Retry-After"] == "5"
