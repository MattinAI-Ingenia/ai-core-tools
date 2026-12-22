"""Integration tests of GET/DELETE /internal/apps/{app_id}/memories/{memory_id}/facts on a real PGVector (db_test).

Memories/silos live in the rolled-back ``db`` session; the facts are written through the real
``PGVectorStore.index_precomputed`` (committed on another connection, removed again by ``pg_cleanup`` after the
``db`` fixture is torn down, so no row lock is left). Only the embeddings are a fake.
"""
import hashlib
import logging
import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import func, select, text

from models.memory import Memory
from models.silo import Silo, SiloType
from repositories.memory_repository import MEMORY_SILO_LOCK_NS
from services.memory_silo_service import hash_external_id
from services.memory_write_service import _fact_documents
from services.silo_service import _get_vector_store
from tests.factories import AgentFactory, EmbeddingServiceFactory, MemoryFactory, UserFactory, configure_factories
from tests.integration.routers.internal._eos_helpers import headers_for, make_app, past
from models.app_collaborator import CollaborationRole, CollaborationStatus
from tests.factories import AppCollaboratorFactory

pytestmark = pytest.mark.integration

SENTINEL = "SENTINEL-4f9c1e7a-private-fact"


class DetEmbeddings(Embeddings):
    @staticmethod
    def _v(t):
        return [b / 255.0 + 0.01 for b in hashlib.sha256(t.encode()).digest()[:8]]

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, t):
        return self._v(t)


def url(app_id, memory_id, tail=""):
    return f"/internal/apps/{app_id}/memories/{memory_id}/facts{tail}"


@pytest.fixture(autouse=True)
def pg_cleanup(test_engine):
    """Autouse so it is set up before ``db`` (torn down after its rollback, no row lock left): drops the
    collections the test wrote."""
    names = []
    yield names
    with test_engine.begin() as c:
        if c.execute(text("SELECT to_regclass('langchain_pg_collection')")).scalar():
            c.execute(text("SET LOCAL lock_timeout = '5s'"))
            c.execute(text("DELETE FROM langchain_pg_embedding WHERE collection_id IN "
                           "(SELECT uuid FROM langchain_pg_collection WHERE name = ANY(:n))"), {"n": names})
            c.execute(text("DELETE FROM langchain_pg_collection WHERE name = ANY(:n)"), {"n": names})


@pytest.fixture
def world(pg_cleanup, client, db, fake_app, owner_headers, monkeypatch):
    monkeypatch.setattr("tools.vector_stores.pgvector_store.get_embeddings_model", lambda es: DetEmbeddings())
    # the fact-edit path embeds through services.memory_silo_service's own import
    monkeypatch.setattr("services.memory_silo_service.get_embeddings_model", lambda es: DetEmbeddings())
    configure_factories(db)
    emb = EmbeddingServiceFactory(app=fake_app)
    mu = MemoryFactory(app=fake_app, embedding_service=emb, scope="user")
    mo = MemoryFactory(app=fake_app, embedding_service=emb, scope="open")
    agent = AgentFactory(app=fake_app, name="Recall Agent")
    db.flush()

    def member(role):
        user = UserFactory()
        AppCollaboratorFactory(app=fake_app, user=user, role=role, status=CollaborationStatus.ACCEPTED,
                               invited_by=fake_app.owner_id)
        db.flush()
        return SimpleNamespace(id=user.user_id, headers=headers_for(user))

    def silo(memory, user_id=None, external_id=None, vdb="PGVECTOR"):
        s = Silo(name=f"memory_{memory.memory_id}_{uuid.uuid4().hex[:6]}", app_id=fake_app.app_id,
                 silo_type=SiloType.MEMORY.value, memory_id=memory.memory_id, user_id=user_id,
                 external_id=external_id, embedding_service_id=emb.service_id, vector_db_type=vdb,
                 fixed_metadata=False, is_frozen=False)
        db.add(s)
        db.flush()
        return s.silo_id

    def seed(silo_id, memory, facts, agent_id=None):
        docs = _fact_documents(silo_id, facts, memory.memory_id, agent_id or agent.agent_id, 1)
        pg_cleanup.append(f"silo_{silo_id}")
        _get_vector_store(vector_db_type="PGVECTOR").index_precomputed(
            f"silo_{silo_id}", docs, [DetEmbeddings._v(f) for f in facts], emb)
        return [d.id for d in docs]

    def similar(silo_id):
        """Documents still stored for the silo, read through the test transaction (sees the endpoint's deletes)."""
        rows = db.execute(text(
            "SELECT e.document FROM langchain_pg_embedding e JOIN langchain_pg_collection c "
            "ON c.uuid = e.collection_id WHERE c.name = :n ORDER BY e.document"), {"n": f"silo_{silo_id}"})
        return [r[0] for r in rows]

    def search(silo_id):
        """pgvector cosine similarity query (what PGVector's search runs) over the test transaction, so it sees the
        endpoint's uncommitted deletes; the langchain wrapper cannot share this connection."""
        vec = "[" + ",".join(str(x) for x in DetEmbeddings._v("anything")) + "]"
        rows = db.execute(text(
            "SELECT e.document FROM langchain_pg_embedding e JOIN langchain_pg_collection c "
            "ON c.uuid = e.collection_id WHERE c.name = :n ORDER BY e.embedding <=> CAST(:v AS vector) LIMIT 50"),
            {"n": f"silo_{silo_id}", "v": vec})
        return sorted(r[0] for r in rows)

    return SimpleNamespace(emb=emb, mu=mu, mo=mo, agent=agent, app=fake_app, owner_id=fake_app.owner_id,
                           owner=owner_headers, member=member, silo=silo, seed=seed, similar=similar, search=search)


def test_user_scope_each_caller_sees_only_own_facts(client, db, world):  # AC-52
    viewer = world.member(CollaborationRole.VIEWER)
    admin = world.member(CollaborationRole.ADMINISTRATOR)
    a_silo, b_silo = world.silo(world.mu, user_id=world.owner_id), world.silo(world.mu, user_id=viewer.id)
    world.seed(a_silo, world.mu, ["A likes tea", "A lives in Bilbao"])
    world.seed(b_silo, world.mu, ["B likes coffee"])
    u = url(world.app.app_id, world.mu.memory_id)

    mine = client.get(u, headers=world.owner).json()
    assert mine["scope"] == "user" and mine["can_delete"] is True and mine["next_cursor"] is None
    assert sorted(i["text"] for i in mine["items"]) == ["A likes tea", "A lives in Bilbao"]
    assert {i["agent_name"] for i in mine["items"]} == {"Recall Agent"} and mine["items"][0]["created_at"]
    theirs = client.get(u, headers=viewer.headers).json()
    assert [i["text"] for i in theirs["items"]] == ["B likes coffee"] and theirs["can_delete"] is True
    # an ADMINISTRATOR does not see anyone else's user silo either
    assert client.get(u, headers=admin.headers).json()["items"] == []


def test_open_scope_common_silo_and_never_external_silos(client, db, world):  # AC-53
    viewer = world.member(CollaborationRole.VIEWER)
    admin = world.member(CollaborationRole.ADMINISTRATOR)
    common = world.silo(world.mo)
    ext = world.silo(world.mo, external_id=hash_external_id("customer-1"))
    world.seed(common, world.mo, ["shared fact"])
    world.seed(ext, world.mo, ["external customer fact"])
    u = url(world.app.app_id, world.mo.memory_id)

    body = client.get(u, headers=viewer.headers).json()
    assert body["scope"] == "open" and body["can_delete"] is False
    assert [i["text"] for i in body["items"]] == ["shared fact"]
    assert client.get(u, headers=admin.headers).json()["can_delete"] is True
    # an e: silo is unreachable even on a user-scope memory
    e_user = world.silo(world.mu, external_id=hash_external_id("customer-2"))
    world.seed(e_user, world.mu, ["external user fact"])
    assert client.get(url(world.app.app_id, world.mu.memory_id), headers=world.owner).json()["items"] == []


def test_not_materialised_lists_empty_and_creates_nothing(client, db, world):  # AC-54
    count = lambda: db.scalar(select(func.count(Silo.silo_id)).where(Silo.memory_id == world.mu.memory_id))
    before = count()
    r = client.get(url(world.app.app_id, world.mu.memory_id), headers=world.owner)
    assert r.status_code == 200 and r.json()["items"] == [] and r.json()["next_cursor"] is None
    assert count() == before


def test_keyset_pagination_is_stable_under_writes(client, db, world):  # AC-54
    viewer = world.member(CollaborationRole.VIEWER)
    sid = world.silo(world.mu, user_id=viewer.id)
    ids = world.seed(sid, world.mu, [f"fact {i}" for i in range(5)])
    u = url(world.app.app_id, world.mu.memory_id)

    p1 = client.get(u, params={"limit": 2}, headers=viewer.headers).json()
    assert len(p1["items"]) == 2 and p1["next_cursor"]
    gone = p1["items"][0]["id"]
    assert client.delete(u + f"/{gone}", headers=viewer.headers).status_code == 204
    world.seed(sid, world.mu, ["inserted between pages"])
    seen, cursor = [i["id"] for i in p1["items"]], p1["next_cursor"]
    while cursor:
        page = client.get(u, params={"limit": 2, "cursor": cursor}, headers=viewer.headers).json()
        seen += [i["id"] for i in page["items"]]
        cursor = page["next_cursor"]
    assert len(seen) == len(set(seen))
    assert set(ids) - {gone} <= set(seen)


def test_validation_and_foreign_app(client, db, world):  # AC-54
    u = url(world.app.app_id, world.mu.memory_id)
    assert client.get(u, params={"cursor": "not-a-uuid"}, headers=world.owner).status_code == 422
    assert client.get(u, params={"limit": 0}, headers=world.owner).status_code == 422
    assert client.get(u, params={"limit": 101}, headers=world.owner).status_code == 422
    foreign = MemoryFactory(app=make_app(db))
    db.flush()
    f = url(world.app.app_id, foreign.memory_id)
    assert client.get(f, headers=world.owner).status_code == 404
    assert client.delete(f + f"/{uuid.uuid4()}", headers=world.owner).status_code == 404


def test_list_ignores_retired_embedding_and_kill_switch(client, db, world, monkeypatch):  # AC-54
    sid = world.silo(world.mu, user_id=world.owner_id)
    world.seed(sid, world.mu, ["still listed"])
    world.emb.end_of_service_at = past()
    db.flush()
    monkeypatch.setenv("AICT_AGENT_MEMORY_ENABLED", "false")
    r = client.get(url(world.app.app_id, world.mu.memory_id), headers=world.owner)
    assert r.status_code == 200 and [i["text"] for i in r.json()["items"]] == ["still listed"]


def test_delete_own_user_fact_any_role(client, db, world):  # AC-55
    viewer = world.member(CollaborationRole.VIEWER)
    other = world.member(CollaborationRole.EDITOR)
    sid, other_sid = world.silo(world.mu, user_id=viewer.id), world.silo(world.mu, user_id=other.id)
    keep, drop = world.seed(sid, world.mu, ["keep me", "drop me"])
    (theirs,) = world.seed(other_sid, world.mu, ["not yours"])
    u = url(world.app.app_id, world.mu.memory_id)

    assert world.similar(sid) and "drop me" in world.similar(sid)
    assert client.delete(u + f"/{drop}", headers=viewer.headers).status_code == 204
    assert world.similar(sid) == ["keep me"]
    assert [i["id"] for i in client.get(u, headers=viewer.headers).json()["items"]] == [keep]
    assert client.delete(u + f"/{drop}", headers=viewer.headers).status_code == 404  # second delete
    assert client.delete(u + f"/{theirs}", headers=viewer.headers).status_code == 404  # another user's id
    assert client.delete(u + "/not-a-uuid", headers=viewer.headers).status_code == 404
    assert world.similar(other_sid) == ["not yours"]


def test_delete_open_requires_administrator_and_skips_external(client, db, world):  # AC-55
    editor = world.member(CollaborationRole.EDITOR)
    admin = world.member(CollaborationRole.ADMINISTRATOR)
    common = world.silo(world.mo)
    ext = world.silo(world.mo, external_id=hash_external_id("customer-1"))
    (fid,) = world.seed(common, world.mo, ["shared fact"])
    (eid,) = world.seed(ext, world.mo, ["external fact"])
    u = url(world.app.app_id, world.mo.memory_id)

    assert client.delete(u + f"/{fid}", headers=editor.headers).status_code == 403
    assert client.delete(u + f"/{uuid.uuid4()}", headers=editor.headers).status_code == 403  # before the id lookup
    assert client.delete(u + f"/{eid}", headers=admin.headers).status_code == 404  # e: silo unreachable
    assert world.similar(ext) == ["external fact"]
    assert client.delete(u + f"/{fid}", headers=admin.headers).status_code == 204
    assert world.similar(common) == []


def test_delete_when_not_materialised_is_404(client, db, world):
    r = client.delete(url(world.app.app_id, world.mu.memory_id, f"/{uuid.uuid4()}"), headers=world.owner)
    assert r.status_code == 404


def test_edit_own_user_fact_replaces_text_and_vector(client, db, world):  # AC-55
    sid = world.silo(world.mu, user_id=world.owner_id)
    keep, drop = world.seed(sid, world.mu, ["keep me", "drop me"])
    u = url(world.app.app_id, world.mu.memory_id)

    r = client.put(u + f"/{drop}", json={"text": "now reads different"}, headers=world.owner)
    assert r.status_code == 200 and r.json()["id"] == drop and r.json()["text"] == "now reads different"
    assert sorted(world.similar(sid)) == ["keep me", "now reads different"]
    # the vector followed the new text: searching for it finds only it and "keep me"
    assert sorted(world.search(sid)) == ["keep me", "now reads different"]
    texts = sorted(i["text"] for i in client.get(u, headers=world.owner).json()["items"])
    assert texts == ["keep me", "now reads different"]
    # metadata (agent/created_at) is untouched by the edit
    meta = db.execute(text(
        "SELECT e.cmetadata FROM langchain_pg_embedding e WHERE e.id = :i"), {"i": drop}).scalar()
    assert meta["agent_id"] == world.agent.agent_id and meta["created_at"]


def test_edit_fact_keeps_other_facts_and_page(client, db, world):
    sid = world.silo(world.mu, user_id=world.owner_id)
    (fid,) = world.seed(sid, world.mu, ["only one"])
    u = url(world.app.app_id, world.mu.memory_id)
    assert client.put(u + f"/{fid}", json={"text": "edited"}, headers=world.owner).status_code == 200
    assert client.put(u + f"/{uuid.uuid4()}", json={"text": "x"}, headers=world.owner).status_code == 404
    assert client.put(u + "/not-a-uuid", json={"text": "x"}, headers=world.owner).status_code == 404
    assert world.similar(sid) == ["edited"]


def test_edit_open_requires_administrator(client, db, world):
    editor = world.member(CollaborationRole.EDITOR)
    admin = world.member(CollaborationRole.ADMINISTRATOR)
    common = world.silo(world.mo)
    (fid,) = world.seed(common, world.mo, ["shared fact"])
    u = url(world.app.app_id, world.mo.memory_id)
    assert client.put(u + f"/{fid}", json={"text": "nope"}, headers=editor.headers).status_code == 403
    assert client.put(u + f"/{uuid.uuid4()}", json={"text": "nope"}, headers=editor.headers).status_code == 403
    assert client.put(u + f"/{fid}", json={"text": "edited by admin"}, headers=admin.headers).status_code == 200
    assert world.similar(common) == ["edited by admin"]


def test_edit_validation_and_not_materialised(client, db, world):
    sid = world.silo(world.mu, user_id=world.owner_id)
    (fid,) = world.seed(sid, world.mu, ["f"])
    u = url(world.app.app_id, world.mu.memory_id, f"/{fid}")
    assert client.put(u, json={"text": ""}, headers=world.owner).status_code == 422
    assert client.put(u, json={"text": "   "}, headers=world.owner).status_code == 422
    assert client.put(u, json={"text": "x" * 501}, headers=world.owner).status_code == 422
    assert client.put(u, json={"text": "x" * 500}, headers=world.owner).status_code == 200
    foreign = MemoryFactory(app=make_app(db))
    db.flush()
    assert client.put(url(world.app.app_id, foreign.memory_id, f"/{fid}"),
                      json={"text": "x"}, headers=world.owner).status_code == 404
    assert client.put(url(world.app.app_id, world.mu.memory_id, f"/{uuid.uuid4()}"),
                      json={"text": "x"}, headers=world.owner).status_code == 404


def test_edit_with_retired_embedding_is_409(client, db, world):
    sid = world.silo(world.mu, user_id=world.owner_id)
    (fid,) = world.seed(sid, world.mu, ["f"])
    world.emb.end_of_service_at = past()
    db.flush()
    r = client.put(url(world.app.app_id, world.mu.memory_id, f"/{fid}"),
                   json={"text": "new"}, headers=world.owner)
    assert r.status_code == 409 and r.json()["error_code"] == "SERVICE_RETIRED"


def test_edit_when_not_materialised_is_404(client, db, world):
    r = client.put(url(world.app.app_id, world.mu.memory_id, f"/{uuid.uuid4()}"),
                   json={"text": "x"}, headers=world.owner)
    assert r.status_code == 404


def test_delete_waits_for_exclusive_purge_lock_then_503(client, db, world, test_engine):
    sid = world.silo(world.mu, user_id=world.owner_id)
    (fid,) = world.seed(sid, world.mu, ["locked"])
    with test_engine.connect() as other:  # a purge/reset holding the exclusive per-silo lock
        other.execute(select(func.pg_advisory_xact_lock(MEMORY_SILO_LOCK_NS, sid)))
        r = client.delete(url(world.app.app_id, world.mu.memory_id, f"/{fid}"), headers=world.owner)
        other.rollback()
    assert r.status_code == 503 and r.headers["Retry-After"]
    assert world.similar(sid) == ["locked"]


def test_vector_store_failure_is_503_without_detail(client, db, world, monkeypatch):
    sid = world.silo(world.mu, user_id=world.owner_id)
    (fid,) = world.seed(sid, world.mu, ["x"])
    from repositories.memory_repository import MemoryRepository

    def boom(*a, **k):
        raise RuntimeError("internal-secret-detail")

    u = url(world.app.app_id, world.mu.memory_id)
    monkeypatch.setattr(MemoryRepository, "list_pgvector_facts", boom)
    monkeypatch.setattr(MemoryRepository, "delete_pgvector_fact", boom)
    for r in (client.get(u, headers=world.owner), client.delete(u + f"/{fid}", headers=world.owner)):
        assert r.status_code == 503 and r.headers["Retry-After"] and "internal-secret" not in r.text


def test_logs_never_contain_fact_text_or_id(client, db, world):  # AC-59
    sid = world.silo(world.mu, user_id=world.owner_id)
    (fid,) = world.seed(sid, world.mu, [SENTINEL])
    u = url(world.app.app_id, world.mu.memory_id)
    lines = []

    class Collect(logging.Handler):  # the app loggers do not propagate to root, so caplog cannot see them
        def emit(self, record):
            lines.append(record.getMessage())

    handler = Collect(logging.DEBUG)
    targets = [logging.getLogger(n) for n in ("services.memory_service", "services.memory_silo_service",
                                              "routers.internal.memories")]
    for t in targets:
        t.addHandler(handler)
    try:
        assert client.get(u, headers=world.owner).json()["items"][0]["text"] == SENTINEL
        assert client.delete(u + f"/{fid}", headers=world.owner).status_code == 204
    finally:
        for t in targets:
            t.removeHandler(handler)
    out = "\n".join(lines)
    assert "memory facts listed" in out and "memory fact delete" in out
    assert SENTINEL not in out and fid not in out


def test_deleted_fact_is_gone_from_similarity_search(client, db, world):  # AC-55
    sid = world.silo(world.mu, user_id=world.owner_id)
    keep, drop = world.seed(sid, world.mu, ["keep me", "drop me"])
    assert world.search(sid) == ["drop me", "keep me"]
    assert client.delete(url(world.app.app_id, world.mu.memory_id, f"/{drop}"), headers=world.owner).status_code == 204
    assert world.search(sid) == ["keep me"]


def test_page_boundary_exactly_limit_has_no_next_cursor(client, db, world):  # AC-54
    sid = world.silo(world.mu, user_id=world.owner_id)
    world.seed(sid, world.mu, [f"f{i}" for i in range(4)])
    u = url(world.app.app_id, world.mu.memory_id)
    page = client.get(u, params={"limit": 4}, headers=world.owner).json()
    assert len(page["items"]) == 4 and page["next_cursor"] is None
    world.seed(sid, world.mu, ["f4"])
    page = client.get(u, params={"limit": 4}, headers=world.owner).json()
    assert len(page["items"]) == 4 and page["next_cursor"]


def test_cursor_accepts_uuid_without_dashes(client, db, world):
    sid = world.silo(world.mu, user_id=world.owner_id)
    world.seed(sid, world.mu, [f"f{i}" for i in range(3)])
    u = url(world.app.app_id, world.mu.memory_id)
    nxt = client.get(u, params={"limit": 2}, headers=world.owner).json()["next_cursor"]
    a = client.get(u, params={"cursor": nxt}, headers=world.owner)
    b = client.get(u, params={"cursor": nxt.replace("-", "")}, headers=world.owner)
    assert a.status_code == b.status_code == 200 and a.json() == b.json() and len(a.json()["items"]) == 1


def test_foreign_cursor_returns_only_callers_rows(client, db, world):
    viewer = world.member(CollaborationRole.VIEWER)
    a_ids = world.seed(world.silo(world.mu, user_id=world.owner_id), world.mu, ["A1", "A2", "A3"])
    world.seed(world.silo(world.mu, user_id=viewer.id), world.mu, ["B1", "B2"])
    u = url(world.app.app_id, world.mu.memory_id)
    texts = {i["text"] for i in client.get(u, params={"cursor": min(a_ids)}, headers=viewer.headers).json()["items"]}
    assert texts <= {"B1", "B2"}


def test_non_member_and_omniadmin_non_member_are_403(client, db, world, admin_headers):
    stranger = headers_for(UserFactory())
    db.flush()
    u = url(world.app.app_id, world.mu.memory_id)
    for h in (stranger, admin_headers):
        assert client.get(u, headers=h).status_code == 403
        assert client.delete(u + f"/{uuid.uuid4()}", headers=h).status_code == 403


def test_qdrant_router_failure_is_503_and_delete_takes_no_lock(client, db, world, monkeypatch):
    from langchain_core.documents import Document
    from repositories.memory_repository import MemoryRepository

    qm = MemoryFactory(app=world.app, embedding_service=world.emb, scope="user", vector_db_type="QDRANT")
    db.flush()
    world.silo(qm, user_id=world.owner_id, vdb="QDRANT")
    store = MagicMock()
    monkeypatch.setattr("services.memory_silo_service._get_vector_store", lambda **k: store)
    lock = MagicMock()
    monkeypatch.setattr(MemoryRepository, "lock_silo_shared", lock)
    u = url(world.app.app_id, qm.memory_id)
    fid = str(uuid.uuid4())

    store.scroll_page.return_value = ([Document(id=fid, page_content="q fact", metadata={"agent_id": 1})], None)
    assert [i["text"] for i in client.get(u, headers=world.owner).json()["items"]] == ["q fact"]
    store.delete_ids.return_value = 1
    assert client.delete(u + f"/{fid}", headers=world.owner).status_code == 204
    store.delete_ids.return_value = 0
    assert client.delete(u + f"/{fid}", headers=world.owner).status_code == 404
    lock.assert_not_called()

    store.scroll_page.side_effect = store.delete_ids.side_effect = RuntimeError("qdrant-secret")
    for r in (client.get(u, headers=world.owner), client.delete(u + f"/{fid}", headers=world.owner)):
        assert r.status_code == 503 and r.headers["Retry-After"] and "qdrant-secret" not in r.text


def test_qdrant_edit_re_retrieves_and_upserts_under_lock(client, db, world, monkeypatch):
    from langchain_core.documents import Document
    from repositories.memory_repository import MemoryRepository

    qm = MemoryFactory(app=world.app, embedding_service=world.emb, scope="user", vector_db_type="QDRANT")
    db.flush()
    world.silo(qm, user_id=world.owner_id, vdb="QDRANT")
    store = MagicMock()
    monkeypatch.setattr("services.memory_silo_service._get_vector_store", lambda **k: store)
    monkeypatch.setattr("services.memory_silo_service.get_embeddings_model", lambda es: DetEmbeddings())
    lock = MagicMock()
    monkeypatch.setattr(MemoryRepository, "lock_silo_shared", lock)
    u = url(world.app.app_id, qm.memory_id)
    fid = str(uuid.uuid4())

    store.get_point.return_value = Document(id=fid, page_content="old text", metadata={"agent_id": 1})
    assert client.put(u + f"/{fid}", json={"text": "new text"}, headers=world.owner).status_code == 200
    lock.assert_called()  # the upsert holds the shared silo lock (a purge must not overlap)
    call = store.index_precomputed.call_args
    assert call.args[1][0].id == fid and call.args[1][0].page_content == "new text"
    assert call.args[1][0].metadata == {"agent_id": 1}
    # a point deleted meanwhile (get_point -> None) is never resurrected
    store.get_point.return_value = None
    assert client.put(u + f"/{fid}", json={"text": "zombie"}, headers=world.owner).status_code == 404
    store.index_precomputed.assert_called_once()
    store.get_point.side_effect = RuntimeError("qdrant-secret")
    r = client.put(u + f"/{fid}", json={"text": "boom"}, headers=world.owner)
    assert r.status_code == 503 and r.headers["Retry-After"] and "qdrant-secret" not in r.text


def _meta(db, fid):
    return db.execute(text("SELECT cmetadata FROM langchain_pg_embedding WHERE id = :i"), {"i": fid}).scalar()


def test_facts_expose_valid_score_and_recall_count_or_null(client, db, world):  # AC-25
    sid = world.silo(world.mu, user_id=world.owner_id)
    ids = dict(zip(("good", "bare", "bad"), world.seed(sid, world.mu, ["good", "bare", "bad"])))
    db.execute(text("UPDATE langchain_pg_embedding SET cmetadata = jsonb_set(jsonb_set(cmetadata, '{score}', "
                    "'5'::jsonb), '{recall_count}', '2'::jsonb) WHERE id = :i"), {"i": ids["good"]})
    db.execute(text("UPDATE langchain_pg_embedding SET cmetadata = cmetadata - 'score' - 'recall_count' "
                    "WHERE id = :i"), {"i": ids["bare"]})
    db.execute(text("UPDATE langchain_pg_embedding SET cmetadata = jsonb_set(jsonb_set(cmetadata, '{score}', "
                    "'\"x\"'::jsonb), '{recall_count}', '-1'::jsonb) WHERE id = :i"), {"i": ids["bad"]})
    items = client.get(url(world.app.app_id, world.mu.memory_id), headers=world.owner).json()["items"]
    got = {i["text"]: (i["score"], i["recall_count"]) for i in items}
    assert got == {"good": (5, 2), "bare": (None, None), "bad": (None, None)}


def test_edit_fact_cannot_set_score_or_recall_count(client, db, world):  # AC-25 PUT, AC-13
    sid = world.silo(world.mu, user_id=world.owner_id)
    (fid,) = world.seed(sid, world.mu, ["old"])
    db.execute(text("UPDATE langchain_pg_embedding SET cmetadata = jsonb_set(jsonb_set(cmetadata, '{score}', "
                    "'5'::jsonb), '{recall_count}', '2'::jsonb) WHERE id = :i"), {"i": fid})
    r = client.put(url(world.app.app_id, world.mu.memory_id) + f"/{fid}",
                   json={"text": "nuevo", "score": 1, "recall_count": 99}, headers=world.owner)
    assert r.status_code == 200 and r.json()["text"] == "nuevo"
    meta = _meta(db, fid)
    assert (meta["score"], meta["recall_count"]) == (5, 2)
