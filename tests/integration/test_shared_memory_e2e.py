"""Shared agent memory, cross-step flows on a real PGVector (db_test): write path -> recall tool, resets, purges.

Nothing is inserted by hand into the vector store: a turn goes through the same steps ``_finalize_turn`` takes
(``apply_turn_exclusion`` -> ``aresolve_active_memories`` -> ``record_turn`` -> background extraction awaited via
``mws._pending``) and reads go through ``resolve`` -> ``build_recall_tool`` -> the real PGVector retriever.
Only the LLM (fixed facts derived from the user text) and the embeddings (deterministic hash vectors) are fakes.
Rows are committed through ``SessionLocal`` (the extractor and the purges open their own sessions) and removed in
teardown.
The fake LLM differs from the one in tests/integration/services/test_memory_write_service.py on purpose: it returns
one fact per ``User:`` line (the user's own text), so what is recalled can be traced to the turn that produced it.
"""
import asyncio
import hashlib
import json
import re
import uuid
from types import SimpleNamespace

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import text

from db.database import SessionLocal, async_engine
from models.agent import Agent
from models.app import App
from models.app_collaborator import AppCollaborator, CollaborationRole, CollaborationStatus
from models.conversation import Conversation
from models.memory import AgentMemory, Memory, MemoryPendingTurn
from models.silo import Silo
from models.user import User
from services import memory_write_service as mws
from services.app_collaboration_service import AppCollaborationService
from services.app_service import AppService
from services.memory_service import MemoryService
from services.memory_silo_service import hash_external_id
from services.user_service import UserService
from tests.factories import AgentFactory, AIServiceFactory, AppFactory, EmbeddingServiceFactory, UserFactory, configure_factories
from tools import memory_tools
from tools.memory.consolidation import CONSOLIDATION_PROMPT
from tools.memory_tools import NO_MEMORIES_MSG, apply_turn_exclusion, aresolve_active_memories, build_recall_tool

pytestmark = pytest.mark.integration


class DetEmbeddings(Embeddings):
    """Deterministic, non-zero vectors (same text -> same vector); k >= facts per silo so ranking never matters."""

    @staticmethod
    def _v(t):
        return [b / 255.0 + 0.01 for b in hashlib.sha256(t.encode()).digest()[:8]]

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, t):
        return self._v(t)


class FakeLLM:
    """Extracts one fact per ``User:`` line of the conversation block (optionally date-prefixed): the user's own text."""

    def __init__(self):
        self.calls = []
        self.consolidations = []  # consolidation calls (every new fact answered "add"); not counted in calls

    def invoke(self, msgs):
        human = msgs[1].content
        if msgs[0].content == CONSOLIDATION_PROMPT:
            self.consolidations.append(human)
            n = len(re.findall(r"^N\d+: ", human, flags=re.M))
            return SimpleNamespace(content=json.dumps(
                {"decisions": [{"new": f"N{i}", "action": "add", "existing": []} for i in range(1, n + 1)]}))
        self.calls.append(human)
        block = human.split("<conversation>", 1)[-1]
        facts = re.findall(r"^(?:\[\d{4}-\d{2}-\d{2}\] )?User: (.+)$", block, flags=re.M)
        return SimpleNamespace(content=json.dumps({"facts": facts}))


@pytest.fixture
def llm(monkeypatch):
    fake = FakeLLM()
    monkeypatch.setattr(mws, "create_llm_from_service", lambda service, temperature=0, **kw: fake)
    monkeypatch.setattr(mws, "get_embeddings_model", lambda es: DetEmbeddings())
    monkeypatch.setattr("tools.vector_stores.pgvector_store.get_embeddings_model", lambda es: DetEmbeddings())
    return fake


@pytest.fixture
def run():
    """One loop per test; the module-level async engine is disposed around it (its pool is loop-bound)."""
    def _drain(loop):
        leftovers = list(mws._pending)
        for t in leftovers:
            t.cancel()
        if leftovers:
            loop.run_until_complete(asyncio.gather(*leftovers, return_exceptions=True))
        mws._pending.clear()
        mws.shutdown_extraction_executor()
        # recall counters of this loop finish before the engine is disposed; stale ones (closed loops) are dropped
        mine = [t for t in memory_tools._count_tasks if t.get_loop() is loop]
        if mine:
            loop.run_until_complete(asyncio.gather(*mine, return_exceptions=True))
        memory_tools._count_tasks.clear()

    loop = asyncio.new_event_loop()
    _drain(loop)
    loop.run_until_complete(async_engine.dispose())
    yield loop.run_until_complete
    _drain(loop)
    loop.run_until_complete(async_engine.dispose())
    loop.close()


@pytest.fixture
def world(test_engine, llm):
    """Users owner/A/B (A and B accepted members) and a factory building Apps with a memory-enabled agent
    linked to a ``user`` memory (``mu``) and an ``open`` memory (``mo``)."""
    tag = uuid.uuid4().hex[:8]
    s = SessionLocal()
    try:
        configure_factories(s)
        owner, a, b = UserFactory(), UserFactory(), UserFactory()
        s.commit()
        w = SimpleNamespace(tag=tag, owner=owner.user_id, A=a.user_id, B=b.user_id, apps=[])
    finally:
        s.close()

    def make_app(n_user=1, n_open=1, members=("A", "B")):
        s = SessionLocal()
        try:
            configure_factories(s)
            app = AppFactory(owner=s.get(User, w.owner))
            emb = EmbeddingServiceFactory(app=app)
            ai = AIServiceFactory(app=app)
            s.flush()
            agent = AgentFactory(app=app, ai_service=ai, has_memory=True)
            s.flush()
            ids = {}
            for key, scope, n in (("mu", "user", n_user), ("mo", "open", n_open)):
                m = Memory(app_id=app.app_id, name=f"{key}-{tag}-{app.app_id}", scope=scope,
                           embedding_service_id=emb.service_id, extraction_prompt="Extract facts",
                           write_every_n_turns=n)
                s.add(m)
                s.flush()
                s.add(AgentMemory(agent_id=agent.agent_id, memory_id=m.memory_id, description=f"{key} notes"))
                ids[key] = m.memory_id
                ids[key + "_name"] = m.name
            for who in members:
                s.add(AppCollaborator(app_id=app.app_id, user_id=getattr(w, who), role=CollaborationRole.EDITOR,
                                      status=CollaborationStatus.ACCEPTED))
            s.commit()
            app_w = SimpleNamespace(app=app.app_id, agent=agent.agent_id, **ids)
        finally:
            s.close()
        w.apps.append(app_w)
        return app_w

    w.make_app = make_app
    yield w
    ids = [x.app for x in w.apps]
    p = {"a": ids}
    with test_engine.begin() as c:  # vector store first, own committed transaction
        if c.execute(text("SELECT to_regclass('langchain_pg_collection')")).scalar():
            names = [f"silo_{r[0]}" for r in c.execute(text('SELECT silo_id FROM "Silo" WHERE app_id = ANY(:a)'), p)]
            c.execute(text("DELETE FROM langchain_pg_embedding WHERE collection_id IN "
                           "(SELECT uuid FROM langchain_pg_collection WHERE name = ANY(:n))"), {"n": names})
            c.execute(text("DELETE FROM langchain_pg_collection WHERE name = ANY(:n)"), {"n": names})
    with test_engine.begin() as c:
        c.execute(text("SET LOCAL lock_timeout = '5s'"))
        for sql in (
            'DELETE FROM "Silo" WHERE app_id = ANY(:a)',
            'DELETE FROM "Memory" WHERE app_id = ANY(:a)',
            'DELETE FROM "Conversation" WHERE agent_id IN (SELECT agent_id FROM "Agent" WHERE app_id = ANY(:a))',
            'DELETE FROM "Agent" WHERE app_id = ANY(:a)',
            'DELETE FROM "AIService" WHERE app_id = ANY(:a)',
            'DELETE FROM embedding_service WHERE app_id = ANY(:a)',
            'DELETE FROM "AppCollaborator" WHERE app_id = ANY(:a)',
            'DELETE FROM "App" WHERE app_id = ANY(:a)',
        ):
            c.execute(text(sql), p)
    try:
        with test_engine.begin() as c:
            c.execute(text("SET LOCAL lock_timeout = '5s'"))
            c.execute(text('DELETE FROM "AppCollaborator" WHERE user_id = ANY(:u)'), {"u": [w.owner, w.A, w.B]})
            c.execute(text('DELETE FROM "User" WHERE user_id = ANY(:u)'), {"u": [w.owner, w.A, w.B]})
    except Exception:  # users are throwaway; never let this undo the cleanup above
        pass


# ---- helpers: a turn, a recall, identities ------------------------------------------------------------

def new_conv(app_w, user_id):
    s = SessionLocal()
    try:
        conv = Conversation(agent_id=app_w.agent, user_id=user_id, session_id=f"conv_{uuid.uuid4().hex[:10]}")
        s.add(conv)
        s.commit()
        return conv.conversation_id
    finally:
        s.close()


def play(user_id, exclude=None):
    """Playground / internal identity."""
    return {"user_id": user_id, "exclude": exclude}


def pub(app_w, entries=None, exclude=None):
    """Public API identity built by the real ``build_public_identity``: ``{memory key: plain external id}``."""
    s = SessionLocal()
    try:
        named = {getattr(app_w, k + "_name"): hash_external_id(v) for k, v in (entries or {}).items()}
        return MemoryService.build_public_identity(s, app_w.app, named, exclude)
    finally:
        s.close()


def turn(run, app_w, conv_id, identity, message, answer="noted", user_id=None):
    """One finished turn exactly as ``_finalize_turn`` does it; the scheduled extraction is awaited."""
    async def go():
        s = SessionLocal()
        try:
            uc = {"app_id": app_w.app, "memory_identity": identity}
            if user_id is not None:
                uc["user_id"] = user_id
            conv = s.get(Conversation, conv_id)
            excluded = apply_turn_exclusion(s, conv, uc, None)
            agent = s.get(Agent, app_w.agent)
            memories = await aresolve_active_memories(agent, uc, expected_app_id=app_w.app)
            ctx = SimpleNamespace(is_chat_turn=False, agent=agent, memory_excluded=excluded, conversation=conv,
                                  memories=memories, user_message=message, user_context=uc)
            mws.record_turn(s, ctx, answer)
        finally:
            s.close()
        await asyncio.gather(*list(mws._pending))
        return memories
    return run(go())


def recall(run, app_w, identity, query="what do you know about me", user_id=None):
    """``{memory_id: recall tool output}`` for the memories active under ``identity``."""
    async def go():
        s = SessionLocal()
        try:
            agent = s.get(Agent, app_w.agent)
            uc = {"app_id": app_w.app, "memory_identity": identity}
            if user_id is not None:
                uc["user_id"] = user_id
            memories = await aresolve_active_memories(agent, uc, expected_app_id=app_w.app)
        finally:
            s.close()
        return {r.memory_id: await build_recall_tool(r).ainvoke({"query": query}) for r in memories}
    return run(go())


def silos(app_w=None, **filters):
    s = SessionLocal()
    try:
        q = s.query(Silo)
        if app_w is not None:
            q = q.filter(Silo.app_id == app_w.app)
        return q.filter_by(**filters).order_by(Silo.silo_id).all()
    finally:
        s.close()


def collections(silo_ids):
    s = SessionLocal()
    try:
        return s.execute(text("SELECT count(*) FROM langchain_pg_collection WHERE name = ANY(:n)"),
                         {"n": [f"silo_{i}" for i in silo_ids]}).scalar()
    finally:
        s.close()


def pending(conv_id=None, memory_id=None, app_w=None, unprocessed=False):
    s = SessionLocal()
    try:
        q = s.query(MemoryPendingTurn)
        if unprocessed:
            q = q.filter(MemoryPendingTurn.processed_at.is_(None))
        if app_w is not None:
            q = q.filter(MemoryPendingTurn.memory_id.in_([app_w.mu, app_w.mo]))
        if conv_id:
            q = q.filter_by(conversation_id=conv_id)
        if memory_id:
            q = q.filter_by(memory_id=memory_id)
        return q.count()
    finally:
        s.close()


# ---- AC-9 / AC-10 -------------------------------------------------------------------------------------

def test_user_scope_each_user_recalls_only_their_own(world, run):  # AC-9
    w, app = world, world.make_app()
    ca, cb = new_conv(app, w.A), new_conv(app, w.B)
    turn(run, app, ca, play(w.A), "Alice likes tea", user_id=w.A)
    turn(run, app, cb, play(w.B), "Bob likes coffee", user_id=w.B)

    out_a = recall(run, app, play(w.A), user_id=w.A)[app.mu]
    out_b = recall(run, app, play(w.B), user_id=w.B)[app.mu]
    assert "Alice likes tea" in out_a and "Bob" not in out_a
    assert "Bob likes coffee" in out_b and "Alice" not in out_b
    assert sorted(s.user_id for s in silos(app, memory_id=app.mu)) == sorted([w.A, w.B])


def test_open_scope_is_shared_between_users(world, run):  # AC-10
    w, app = world, world.make_app()
    ca = new_conv(app, w.A)
    turn(run, app, ca, play(w.A), "The release is on Friday", user_id=w.A)

    seen_by_b = recall(run, app, play(w.B), user_id=w.B)[app.mo]
    assert "The release is on Friday" in seen_by_b
    assert len(silos(app, memory_id=app.mo)) == 1  # one common silo


# ---- AC-11 / AC-12 ------------------------------------------------------------------------------------

def test_external_ids_a_and_b_are_separate_silos(world, run):  # AC-11
    w, app = world, world.make_app()
    for ext, msg in (("a", "Client A prefers email"), ("b", "Client B prefers phone")):
        turn(run, app, new_conv(app, None), pub(app, {"mu": ext}), msg)

    out_a = recall(run, app, pub(app, {"mu": "a"}))[app.mu]
    out_b = recall(run, app, pub(app, {"mu": "b"}))[app.mu]
    assert "Client A prefers email" in out_a and "Client B" not in out_a
    assert "Client B prefers phone" in out_b and "Client A" not in out_b
    assert len(silos(app, memory_id=app.mu)) == 2


def test_external_id_equal_to_a_user_id_reaches_neither_the_user_silo_nor_the_common_one(world, run):  # AC-11
    w, app = world, world.make_app()
    turn(run, app, new_conv(app, w.A), play(w.A), "Alice private note", user_id=w.A)
    turn(run, app, new_conv(app, w.A), play(w.A), "Common note", user_id=w.A)

    own = recall(run, app, play(w.A), user_id=w.A)  # positive precondition: the data is really there
    assert "Alice private note" in own[app.mu] and "Common note" in own[app.mo]
    forged = pub(app, {"mu": str(w.A), "mo": str(w.A)})
    out = recall(run, app, forged)
    assert out == {app.mu: NO_MEMORIES_MSG, app.mo: NO_MEMORIES_MSG}
    # the forged external id never materialised a silo either (read path creates nothing)
    assert all(s.external_id is None for s in silos(app))


def test_public_without_external_id_shares_the_playground_open_silo_and_skips_user_memory(world, run):  # AC-12
    w, app = world, world.make_app()
    turn(run, app, new_conv(app, w.A), play(w.A), "Playground fact", user_id=w.A)

    conv = new_conv(app, None)
    active = turn(run, app, conv, pub(app), "Api fact")  # the turn completes: no error, no user-scope tool
    assert [r.memory_id for r in active] == [app.mo]
    assert pending(conv, app.mu) == 0
    assert not [s for s in silos(app, memory_id=app.mu) if s.user_id is None]  # nothing written for ``user`` w/o id

    open_silos = silos(app, memory_id=app.mo)
    assert len(open_silos) == 1 and open_silos[0].user_id is None and open_silos[0].external_id is None
    api_view = recall(run, app, pub(app))
    assert list(api_view) == [app.mo]  # no recall tool for the user memory
    assert "Playground fact" in api_view[app.mo] and "Api fact" in api_view[app.mo]
    assert "Api fact" in recall(run, app, play(w.B), user_id=w.B)[app.mo]  # and the playground reads the API's write


# ---- AC-6 ---------------------------------------------------------------------------------------------

def test_reset_empties_every_silo_keeps_the_memory_and_does_not_reextract(world, run, llm):  # AC-6
    w, app = world, world.make_app()
    ca, cb, cx = new_conv(app, w.A), new_conv(app, w.B), new_conv(app, None)
    turn(run, app, ca, play(w.A), "Alice likes tea", user_id=w.A)
    turn(run, app, cb, play(w.B), "Bob likes coffee", user_id=w.B)
    turn(run, app, cx, pub(app, {"mu": "x1"}), "External fact")
    assert "Alice likes tea" in recall(run, app, play(w.A), user_id=w.A)[app.mo]
    calls_before = len(llm.calls)
    silo_ids = [s.silo_id for s in silos(app)]

    assert MemoryService.reset_memory(app.app, app.mu) is True
    assert MemoryService.reset_memory(app.app, app.mo) is True

    for identity, uid in ((play(w.A), w.A), (play(w.B), w.B)):
        assert set(recall(run, app, identity, user_id=uid).values()) == {NO_MEMORIES_MSG}
    assert recall(run, app, pub(app, {"mu": "x1"}))[app.mu] == NO_MEMORIES_MSG
    # the memory, its association and its silo rows survive; only the collections were emptied
    s = SessionLocal()
    try:
        assert s.query(Memory).filter(Memory.app_id == app.app).count() == 2
        assert s.query(AgentMemory).filter_by(agent_id=app.agent).count() == 2
    finally:
        s.close()
    assert [x.silo_id for x in silos(app)] == silo_ids
    assert pending(app_w=app, unprocessed=True) == 0  # nothing buffered
    assert pending(app_w=app) > 0  # the context rows survive the reset

    turn(run, app, ca, play(w.A), "Alice now likes juice", user_id=w.A)
    assert len(llm.calls) > calls_before
    tail = [c.split("<conversation>", 1)[-1] for c in llm.calls[calls_before:]]
    assert all("tea" not in c and "Bob" not in c for c in tail)  # only the new turn is extracted
    assert any("tea" in c.split("<conversation>", 1)[0] for c in llm.calls[calls_before:])  # as context only
    out = recall(run, app, play(w.A), user_id=w.A)[app.mu]
    assert "Alice now likes juice" in out and "likes tea" not in out


# ---- AC-28 --------------------------------------------------------------------------------------------

def test_excluded_conversation_still_recalls_never_records_and_cadence_counts_only_recorded_turns(world, run, llm):  # AC-28
    w, app = world, world.make_app(n_user=100, n_open=2)  # mu never due: only mo extracts
    seed = new_conv(app, w.B)
    turn(run, app, seed, play(w.B), "Seeded one", user_id=w.B)
    turn(run, app, seed, play(w.B), "Seeded two", user_id=w.B)  # N=2 -> extracted
    assert "Seeded one" in recall(run, app, play(w.B), user_id=w.B)[app.mo]
    calls = len(llm.calls)

    conv = new_conv(app, w.A)
    turn(run, app, conv, play(w.A), "included before", user_id=w.A)
    assert pending(conv, app.mo) == 1
    # excluding drops what was buffered; the recall tool keeps working while excluded
    active = turn(run, app, conv, play(w.A, exclude=True), "excluded one", user_id=w.A)
    assert pending(conv) == 0 and active  # tool resolved
    turn(run, app, conv, play(w.A, exclude=True), "excluded two", user_id=w.A)
    assert pending(conv) == 0 and len(llm.calls) == calls
    assert "Seeded one" in recall(run, app, play(w.A, exclude=True), user_id=w.A)[app.mo]

    # re-included: cadence restarts from the recorded turns only (1 -> below N=2, 2 -> extracted)
    turn(run, app, conv, play(w.A, exclude=False), "back one", user_id=w.A)
    assert pending(conv, app.mo) == 1 and len(llm.calls) == calls
    turn(run, app, conv, play(w.A, exclude=False), "back two", user_id=w.A)
    assert len(llm.calls) == calls + 1
    batch = llm.calls[-1]
    assert "back one" in batch and "back two" in batch
    assert not any(x in batch for x in ("included before", "excluded one", "excluded two"))
    out = recall(run, app, play(w.A), user_id=w.A)[app.mo]
    assert "back one" in out and "excluded" not in out and "included before" not in out


# ---- AC-38 / AC-39 / AC-40 ----------------------------------------------------------------------------

def _populate(run, w, app):
    """User silos for A and B, the common open silo and one external-id silo; returns {name: silo ids}."""
    turn(run, app, new_conv(app, w.owner), play(w.A), f"A fact {app.app}", user_id=w.A)
    turn(run, app, new_conv(app, w.owner), play(w.B), f"B fact {app.app}", user_id=w.B)
    turn(run, app, new_conv(app, None), pub(app, {"mu": "ext"}), f"Ext fact {app.app}")
    groups = {
        "a": [s.silo_id for s in silos(app, memory_id=app.mu, user_id=w.A)],
        "b": [s.silo_id for s in silos(app, memory_id=app.mu, user_id=w.B)],
        "open": [s.silo_id for s in silos(app, memory_id=app.mo)],
        "ext": [s.silo_id for s in silos(app, memory_id=app.mu) if s.external_id],
    }
    assert all(groups.values()), groups
    assert collections([i for v in groups.values() for i in v]) == sum(len(v) for v in groups.values())
    return groups


def test_delete_app_leaves_no_silo_rows_and_no_collections(world, run):  # AC-38
    w, app, other = world, world.make_app(), world.make_app()
    mine, theirs = _populate(run, w, app), _populate(run, w, other)
    mine_ids = [i for v in mine.values() for i in v]
    assert len(mine_ids) == 4 and collections(mine_ids) == 4

    s = SessionLocal()
    try:
        assert AppService(s).delete_app(app.app) is True
    finally:
        s.close()

    assert len(silos(app)) == 0 and collections(mine_ids) == 0  # preconditions asserted above (4 silos, 4 collections)
    s = SessionLocal()
    try:
        assert s.query(Memory).filter(Memory.app_id == app.app).count() == 0
    finally:
        s.close()
    assert collections([i for v in theirs.values() for i in v]) == 4  # the other App is untouched


def test_delete_user_purges_their_user_silos_in_every_app_and_keeps_open_ones(world, run):  # AC-39
    w = world
    app1, app2 = w.make_app(), w.make_app()
    s1, s2 = _populate(run, w, app1), _populate(run, w, app2)
    gone = s1["a"] + s2["a"]
    kept = s1["b"] + s2["b"] + s1["open"] + s2["open"] + s1["ext"] + s2["ext"]
    assert collections(gone + kept) == len(gone + kept)

    s = SessionLocal()
    try:
        assert UserService.delete_user(s, w.A, actor_user_id=w.owner, mode="block") is True
    finally:
        s.close()

    assert collections(gone) == 0 and silos(user_id=w.A) == []
    assert collections(kept) == len(kept) and len(silos(app1)) == 3 and len(silos(app2)) == 3
    assert recall(run, app1, play(w.B), user_id=w.B)[app1.mu].count("B fact") == 1  # B still reads their silo


def test_removing_a_member_purges_their_silos_in_that_app_only(world, run):  # AC-40
    w = world
    app1, app2 = w.make_app(), w.make_app()
    s1, s2 = _populate(run, w, app1), _populate(run, w, app2)

    s = SessionLocal()
    try:
        assert AppCollaborationService(s).remove_collaborator(app1.app, w.A, w.owner) is True
    finally:
        s.close()

    assert collections(s1["a"]) == 0 and silos(app1, user_id=w.A) == []
    kept = s2["a"] + s1["b"] + s1["open"] + s1["ext"]
    assert collections(kept) == len(kept)
    assert len(silos(app2, user_id=w.A)) == 1  # the other App keeps their silo
