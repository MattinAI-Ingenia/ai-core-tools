"""Memory write path on a real DB: turn buffer, claim (SKIP LOCKED), extraction, closed log reasons.

Committed rows through independent ``SessionLocal`` sessions (the extractor opens its own), removed in teardown.
The LLM and the vector store are deterministic fakes.
"""
import hashlib
import json
import logging
import re
import threading
import time
import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from langchain_core.embeddings import Embeddings
from sqlalchemy import text

from db.database import SessionLocal
from models.agent import Agent
from models.app import App
from models.ai_service import AIService
from models.conversation import Conversation
from models.embedding_service import EmbeddingService
from models.memory import AgentMemory, Memory, MemoryPendingTurn
from models.silo import Silo
from services import memory_write_service as mws
from services.memory_silo_service import SiloKey
from tests.factories import AgentFactory, AIServiceFactory, AppFactory, EmbeddingServiceFactory, UserFactory, configure_factories
from tools.memory.consolidation import CONSOLIDATION_PROMPT
from tools.memory_tools import ResolvedMemory

pytestmark = pytest.mark.integration

SENTINEL = "SENTINEL-9f3a1c"


class FakeLLM:
    def __init__(self, answer=None, delay=0.0):
        self.answer = answer or (lambda msgs: json.dumps({"facts": ["likes tea"]}))
        self.delay = delay
        self.calls = []
        self._lock = threading.Lock()

    def invoke(self, msgs):
        with self._lock:
            self.calls.append(msgs)
        if self.delay:
            time.sleep(self.delay)
        out = self.answer(msgs)
        if isinstance(out, Exception):
            raise out
        return SimpleNamespace(content=out)


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[float(len(t)), 1.0] for t in texts]


class FakeStore:
    def __init__(self):
        self.data = {}  # collection -> {id: text}

    def index_precomputed(self, collection, docs, vectors, embedding_service=None):
        assert len(docs) == len(vectors)
        self.data.setdefault(collection, {}).update({d.id: d.page_content for d in docs})

    def all_facts(self):
        return [t for c in self.data.values() for t in c.values()]


@pytest.fixture
def world(test_engine):
    tag = uuid.uuid4().hex[:8]
    s = SessionLocal()
    try:
        configure_factories(s)
        owner, stranger = UserFactory(), UserFactory()
        app = AppFactory(owner=owner)
        emb = EmbeddingServiceFactory(app=app)
        ai = AIServiceFactory(app=app)
        s.flush()
        agent = AgentFactory(app=app, ai_service=ai, has_memory=True)
        s.flush()
        mems = {}
        for name, scope, n in (("m3", "open", 3), ("m2", "user", 2)):
            m = Memory(app_id=app.app_id, name=f"{name}-{tag}", scope=scope, embedding_service_id=emb.service_id,
                       extraction_prompt=f"prompt {SENTINEL}", write_every_n_turns=n)
            s.add(m)
            s.flush()
            s.add(AgentMemory(agent_id=agent.agent_id, memory_id=m.memory_id, description="d"))
            mems[name] = m.memory_id
        conv = Conversation(agent_id=agent.agent_id, user_id=owner.user_id, session_id=f"conv_{tag}")
        s.add(conv)
        s.commit()
        w = SimpleNamespace(
            app=app.app_id, agent=agent.agent_id, ai=ai.service_id, emb=emb.service_id, owner=owner.user_id,
            stranger=stranger.user_id, conv=conv.conversation_id, m3=mems["m3"], m2=mems["m2"],
            owner_email=owner.email)
    finally:
        s.close()
    yield w
    with test_engine.begin() as c:
        c.execute(text("SET LOCAL lock_timeout = '5s'"))
        p = {"a": w.app}
        c.execute(text('DELETE FROM "Silo" WHERE app_id = :a'), p)
        c.execute(text('DELETE FROM "Memory" WHERE app_id = :a'), p)
        c.execute(text('DELETE FROM "Conversation" WHERE agent_id IN (SELECT agent_id FROM "Agent" WHERE app_id=:a)'), p)
        c.execute(text('DELETE FROM "Agent" WHERE app_id = :a'), p)
        c.execute(text('DELETE FROM "AIService" WHERE app_id = :a'), p)
        c.execute(text('DELETE FROM embedding_service WHERE app_id = :a'), p)
        c.execute(text('DELETE FROM "AppCollaborator" WHERE app_id = :a'), p)
        c.execute(text('DELETE FROM "App" WHERE app_id = :a'), p)
        c.execute(text('DELETE FROM "User" WHERE user_id IN (:o, :s)'), {"o": w.owner, "s": w.stranger})


@pytest.fixture(autouse=True)
def _propagate_logs(monkeypatch):
    """The app logger does not propagate; let caplog see every logger."""
    for lg in list(logging.root.manager.loggerDict.values()):
        if isinstance(lg, logging.Logger):
            monkeypatch.setattr(lg, "propagate", True)


@pytest.fixture
def fakes(monkeypatch):
    llm, store = FakeLLM(), FakeStore()
    limits = {}

    def make(service, temperature=0, **kw):
        limits.update(kw)
        return llm

    monkeypatch.setattr(mws, "create_llm_from_service", make)
    monkeypatch.setattr(mws, "_get_vector_store", lambda **kw: store)
    monkeypatch.setattr(mws, "get_embeddings_model", lambda es: FakeEmbeddings())
    return SimpleNamespace(llm=llm, store=store, limits=limits)


def _add(w, memory_id, k, *, start=0, complete=True, user=None, ext=None, user_text="u", answer="a", billing=None):
    s = SessionLocal()
    try:
        for i in range(start, start + k):
            s.add(MemoryPendingTurn(
                conversation_id=w.conv, memory_id=memory_id, silo_user_id=user, external_id=ext,
                billing_user_id=billing, user_text=f"{user_text}{i}", assistant_text=f"{answer}{i}" if complete else None))
        s.commit()
    finally:
        s.close()


def _rows(w, memory_id=None):
    s = SessionLocal()
    try:
        q = s.query(MemoryPendingTurn).filter(MemoryPendingTurn.conversation_id == w.conv)
        if memory_id:
            q = q.filter(MemoryPendingTurn.memory_id == memory_id)
        return q.order_by(MemoryPendingTurn.id).all()
    finally:
        s.close()


def _unprocessed(w, memory_id):
    return [r for r in _rows(w, memory_id) if r.processed_at is None]


def _context(w, memory_id):
    return [r for r in _rows(w, memory_id) if r.processed_at is not None]


def _silos(w):
    s = SessionLocal()
    try:
        return s.query(Silo).filter(Silo.app_id == w.app).count()
    finally:
        s.close()


def _update(model, pk_col, pk, **vals):
    s = SessionLocal()
    try:
        s.query(model).filter(pk_col == pk).update(vals)
        s.commit()
    finally:
        s.close()


def _human(call):
    return call[1].content


# ---- AC-19 / AC-21 / AC-50 -------------------------------------------------------------------

def test_cadence_and_window(world, fakes):
    w = world
    _add(w, w.m3, 2)
    mws._extract_conversation(w.conv)
    assert fakes.llm.calls == [] and len(_rows(w, w.m3)) == 2
    _add(w, w.m3, 1, start=2)
    mws._extract_conversation(w.conv)
    assert len(fakes.llm.calls) == 1 and _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2
    human = _human(fakes.llm.calls[0])
    assert human.startswith("<conversation>") and human.count("User: ") == 3
    assert re.search(r"^\[\d{4}-\d{2}-\d{2}\] User: u0$", human, flags=re.M) and "Assistant: a2" in human
    assert mws.FORMAT_SUFFIX in fakes.llm.calls[0][0].content and fakes.llm.calls[0][0].content.startswith("prompt")
    _add(w, w.m3, 3, start=3)
    mws._extract_conversation(w.conv)
    assert len(fakes.llm.calls) == 2
    second = _human(fakes.llm.calls[1])
    ctx, conv = second.split("<conversation>", 1)
    assert second.startswith("<context>") and "User: u1" in ctx and "User: u2" in ctx  # the 2 newest of batch 1
    assert "User: u3" in conv and "User: u5" in conv and "u0" not in second  # only turns 4-6 are extracted
    assert "u1" not in conv and "u2" not in conv
    assert all(re.match(r"\[\d{4}-\d{2}-\d{2}\] User: ", ln) for ln in second.split("\n") if "User: " in ln)


def test_independent_cadence_per_memory(world, fakes):
    w = world
    _add(w, w.m2, 2, user=w.owner)
    _add(w, w.m3, 2)
    mws._extract_conversation(w.conv)
    assert len(fakes.llm.calls) == 1  # only the N=2 memory fired
    assert _unprocessed(w, w.m2) == [] and len(_context(w, w.m2)) == 2 and len(_rows(w, w.m3)) == 2


# ---- AC-22 -----------------------------------------------------------------------------------

def test_concurrent_triggers_process_each_turn_once(world, monkeypatch):
    w = world
    llm, store = FakeLLM(delay=0.6), FakeStore()
    monkeypatch.setattr(mws, "create_llm_from_service", lambda service, temperature=0, **kw: llm)
    monkeypatch.setattr(mws, "_get_vector_store", lambda **kw: store)
    monkeypatch.setattr(mws, "get_embeddings_model", lambda es: FakeEmbeddings())
    _add(w, w.m3, 3)
    ts = [threading.Thread(target=mws._extract_conversation, args=(w.conv,)) for _ in range(2)]
    [t.start() for t in ts]
    [t.join(30) for t in ts]
    assert len(llm.calls) == 1 and _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2


# ---- AC-23 / AC-26 ---------------------------------------------------------------------------

def test_failure_keeps_rows_and_next_trigger_includes_them(world, fakes, caplog):
    w = world
    _add(w, w.m3, 3)
    fakes.llm.answer = lambda msgs: RuntimeError("boom")
    mws._extract_conversation(w.conv)
    assert len(_rows(w, w.m3)) == 3 and fakes.store.all_facts() == []
    fakes.llm.answer = lambda msgs: json.dumps({"facts": ["ok"]})
    _add(w, w.m3, 1, start=3)
    mws._extract_conversation(w.conv)
    assert "User: u0" in _human(fakes.llm.calls[-1]) and "User: u3" in _human(fakes.llm.calls[-1])
    assert _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2 and fakes.store.all_facts() == ["ok"]


@pytest.mark.parametrize("bad", ["not json", '{"facts": "x"}', '{"facts": [1]}', '{"facts": [], "extra": 1}', "[]", ""])
def test_invalid_output_writes_nothing_and_drops_the_batch(  # AC-9
        world, fakes, caplog, bad):
    w = world
    _add(w, w.m3, 3)
    fakes.llm.answer = lambda msgs: bad
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert _rows(w, w.m3) == [] and fakes.store.all_facts() == [] and _silos(w) == 0  # poison batch dropped
    assert "reason=invalid_output" in caplog.text


def test_caps_fences_and_dedupe(world, fakes, monkeypatch):
    w = world
    monkeypatch.setenv("AICT_MEMORY_MAX_FACTS_PER_EXTRACTION", "2")
    monkeypatch.setenv("AICT_MEMORY_MAX_CHARS_PER_FACT", "10")
    fakes.llm.answer = lambda msgs: "```json\n" + json.dumps(
        {"facts": ["  Likes  Tea  ", "likes tea", "", "x" * 50, "third"]}) + "\n```"
    _add(w, w.m3, 3)
    mws._extract_conversation(w.conv)
    assert sorted(fakes.store.all_facts()) == ["Likes Tea", "xxxxxxxxxx"]
    assert _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2
    # an identical fact in a later extraction upserts the same id
    fakes.llm.answer = lambda msgs: json.dumps({"facts": ["LIKES TEA"]})
    _add(w, w.m3, 3, start=3)
    mws._extract_conversation(w.conv)
    (collection,) = fakes.store.data
    assert len(fakes.store.data[collection]) == 2


# ---- AC-20 / AC-28 / AC-32 / AC-36 -----------------------------------------------------------

def _ctx(w, *, memories, excluded=False, has_memory=True, chat=False, user_message="hello"):
    return SimpleNamespace(
        is_chat_turn=chat, agent=SimpleNamespace(has_memory=has_memory), memory_excluded=excluded,
        conversation=SimpleNamespace(conversation_id=w.conv), memories=memories, user_message=user_message,
        user_context={"user_id": w.owner})


def _resolved(w, memory_id, key=None, scope_open=True):
    return ResolvedMemory(memory_id=memory_id, name="n", description="d", recall_k=5,
                          key=key or SiloKey("o", None, None), app_id=w.app)


def test_record_turn_conditions(world, fakes, monkeypatch):
    w = world
    s = SessionLocal()
    try:
        r = [_resolved(w, w.m3)]
        for ctx in (_ctx(w, memories=r, has_memory=False), _ctx(w, memories=r, excluded=True),
                    _ctx(w, memories=r, chat=True), _ctx(w, memories=[])):
            mws.record_turn(s, ctx, "answer")
        assert _rows(w) == []
        monkeypatch.setenv("AICT_AGENT_MEMORY_ENABLED", "false")  # AC-32
        mws.record_turn(s, _ctx(w, memories=r), "answer")
        assert _rows(w) == []
        monkeypatch.delenv("AICT_AGENT_MEMORY_ENABLED")
        mws.record_turn(s, _ctx(w, memories=r), {"k": "é"})
        (row,) = _rows(w)
        assert row.assistant_text == '{"k": "é"}' and row.user_text == "hello" and row.billing_user_id == w.owner
        assert row.silo_user_id is None and row.external_id is None
    finally:
        s.close()


def test_record_turn_keys_and_overflow(world, fakes, monkeypatch, caplog):
    w = world
    monkeypatch.setattr(mws, "MAX_PENDING_TURNS_PER_CONVERSATION", 2)
    s = SessionLocal()
    try:
        r = [_resolved(w, w.m2, SiloKey("u", w.owner, None)), _resolved(w, w.m3, SiloKey("e", None, "a" * 64))]
        with caplog.at_level(logging.INFO):
            for i in range(3):
                mws.record_turn(s, _ctx(w, memories=r, user_message=f"t{i}"), "x")
        rows = _rows(w)
        assert len(rows) == 4 and {x.user_text for x in rows} == {"t1", "t2"}
        assert {(x.silo_user_id, x.external_id) for x in rows} == {(w.owner, None), (None, "a" * 64)}
        assert "reason=buffer_overflow" in caplog.text
    finally:
        s.close()


def test_excluded_conversation_not_extracted_then_reincluded(world, fakes):
    w = world
    _add(w, w.m3, 3)
    _update(Conversation, Conversation.conversation_id, w.conv, memory_excluded=True)
    mws._extract_conversation(w.conv)
    assert fakes.llm.calls == [] and len(_rows(w, w.m3)) == 3
    _update(Conversation, Conversation.conversation_id, w.conv, memory_excluded=False)
    mws._extract_conversation(w.conv)
    assert len(fakes.llm.calls) == 1


def test_disabled_agent_or_kill_switch_extracts_nothing(world, fakes, monkeypatch):
    w = world
    _add(w, w.m3, 3)
    _update(Agent, Agent.agent_id, w.agent, has_memory=False)
    mws._extract_conversation(w.conv)
    _update(Agent, Agent.agent_id, w.agent, has_memory=True, memory_enabled=False)
    mws._extract_conversation(w.conv)
    _update(Agent, Agent.agent_id, w.agent, memory_enabled=True)
    monkeypatch.setenv("AICT_AGENT_MEMORY_ENABLED", "false")
    mws._extract_conversation(w.conv)
    assert fakes.llm.calls == [] and len(_rows(w, w.m3)) == 3 and _silos(w) == 0


def test_retired_extraction_llm_or_embedding_skipped(world, fakes, caplog):
    w = world
    _add(w, w.m3, 3)
    past = datetime.utcnow() - timedelta(days=1)
    _update(AIService, AIService.service_id, w.ai, end_of_service_at=past)
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert "reason=extraction_llm_retired" in caplog.text and fakes.llm.calls == []
    _update(AIService, AIService.service_id, w.ai, end_of_service_at=None)
    from models.embedding_service import EmbeddingService
    _update(EmbeddingService, EmbeddingService.service_id, w.emb, end_of_service_at=past)
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert "reason=embedding_retired" in caplog.text and fakes.llm.calls == [] and len(_rows(w, w.m3)) == 3


# ---- writer guards ----------------------------------------------------------------------------

def test_revoked_writer_group_dropped_without_silo(  # AC-9
        world, fakes, caplog):
    w = world
    _add(w, w.m2, 2, user=w.stranger)  # not a member of the app
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert "reason=access_revoked" in caplog.text and _silos(w) == 0 and fakes.store.all_facts() == []
    assert _rows(w, w.m2) == []


def test_member_writes_user_silo(world, fakes):
    w = world
    _add(w, w.m2, 2, user=w.owner)
    mws._extract_conversation(w.conv)
    assert _silos(w) == 1 and fakes.store.all_facts() == ["likes tea"]


def test_silo_purged_concurrently_skips_group(  # AC-9
        world, fakes, monkeypatch, caplog):
    w = world
    monkeypatch.setattr(mws.MemorySiloService, "get_or_create_silo", staticmethod(lambda db, m, k: None))
    _add(w, w.m3, 3)
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert "reason=memory_gone" in caplog.text and fakes.store.all_facts() == [] and _rows(w, w.m3) == []


def test_disassociated_memory_not_processed(world, fakes):
    w = world
    _add(w, w.m3, 3)
    s = SessionLocal()
    try:
        s.query(AgentMemory).filter_by(memory_id=w.m3).delete()
        s.commit()
    finally:
        s.close()
    mws._extract_conversation(w.conv)
    assert fakes.llm.calls == []


# ---- pause / resume (AD-9) --------------------------------------------------------------------

def test_paused_turn_completed_on_resume(world, fakes):
    w = world
    s = SessionLocal()
    try:
        r = [_resolved(w, w.m3)]
        mws.record_paused_turn(s, _ctx(w, memories=r, user_message="original"))
        (row,) = _rows(w)
        assert row.assistant_text is None and row.user_text == "original"
        mws.record_paused_turn(s, _ctx(w, memories=r, user_message="again"))  # orphan replaced
        assert [x.user_text for x in _rows(w)] == ["again"]
        mws.complete_paused_turn(s, _ctx(w, memories=[]), "final")
        (row,) = _rows(w)
        assert row.assistant_text == "final" and row.user_text == "again"
        # a normal turn removes incomplete orphans
        mws.record_paused_turn(s, _ctx(w, memories=r, user_message="p"))
        mws.record_turn(s, _ctx(w, memories=r, user_message="n"), "ans")
        assert [x.user_text for x in _rows(w)] == ["again", "n"]
    finally:
        s.close()


def test_incomplete_rows_not_counted(world, fakes):
    w = world
    _add(w, w.m3, 3, complete=False)
    mws._extract_conversation(w.conv)
    assert fakes.llm.calls == [] and len(_rows(w, w.m3)) == 3


# ---- AC-43: no content in logs ----------------------------------------------------------------

def test_logs_never_carry_content(world, fakes, caplog):
    w = world
    ext = "b" * 64
    fakes.llm.answer = lambda msgs: json.dumps({"facts": [f"fact {SENTINEL}"]})
    s = SessionLocal()
    try:
        with caplog.at_level(logging.DEBUG):
            r = [_resolved(w, w.m3, SiloKey("e", None, ext))]
            for i in range(3):
                mws.record_turn(s, _ctx(w, memories=r, user_message=f"msg {SENTINEL}"), f"reply {SENTINEL}")
            mws._extract_conversation(w.conv)
    finally:
        s.close()
    assert fakes.store.all_facts() == [f"fact {SENTINEL}"]
    assert SENTINEL not in caplog.text and ext not in caplog.text
    assert "reason=written" in caplog.text


# ---- lease design: nobody is blocked while the LLM runs ---------------------------------------

def test_reset_is_not_blocked_during_a_slow_llm_and_dropped_rows_are_skipped(world, fakes):
    from repositories.internal_chat_repository import set_local_timeouts
    from repositories.memory_repository import MemoryRepository
    w = world
    _add(w, w.m3, 3)
    entered, release = threading.Event(), threading.Event()

    def slow(msgs):
        entered.set()
        release.wait(20)
        return json.dumps({"facts": ["late"]})

    fakes.llm.answer = slow
    t = threading.Thread(target=mws._extract_conversation, args=(w.conv,))
    t.start()
    assert entered.wait(15)
    s = SessionLocal()
    try:
        t0 = time.monotonic()
        set_local_timeouts(s, 1000, 3000)
        MemoryRepository.delete_pending_for_conversation(s, w.conv)  # what a reset does
        s.commit()
        assert time.monotonic() - t0 < 1.5
    finally:
        s.close()
    release.set()
    t.join(20)
    assert fakes.store.all_facts() == [] and _silos(w) == 0  # rows vanished meanwhile: nothing written


def test_lease_is_released_and_llm_limits_are_passed(world, fakes):
    from repositories.memory_repository import MemoryRepository
    w = world
    _add(w, w.m3, 3)
    mws._extract_conversation(w.conv)
    assert fakes.limits == {"timeout": mws._LLM_TIMEOUT_S, "max_retries": mws._LLM_MAX_RETRIES}
    s = SessionLocal()
    try:
        lease = MemoryRepository.try_acquire_lease(s, w.conv, w.m3)
        assert lease is not None  # free again after the extraction
        assert MemoryRepository.try_acquire_lease(s, w.conv, w.m3) is None  # busy while held
        MemoryRepository.release_lease(lease, w.conv, w.m3)
    finally:
        s.close()


def test_every_llm_call_is_billed_even_failed_ones(world, fakes, monkeypatch):
    w = world
    _add(w, w.m3, 3, billing=w.owner)
    fakes.llm.answer = lambda msgs: RuntimeError("boom")
    calls = []
    monkeypatch.setattr("services.usage_tracking_service.UsageTrackingService.record_system_llm_call",
                        staticmethod(lambda db, uid: calls.append(uid)))
    _update(AIService, AIService.service_id, w.ai, app_id=None)  # a system service
    try:
        mws._extract_conversation(w.conv)
    finally:
        _update(AIService, AIService.service_id, w.ai, app_id=w.app)
    assert calls == [w.owner] and len(_rows(w, w.m3)) == 3


def test_row_key_inconsistent_with_scope_is_dropped(world, fakes):
    w = world
    _add(w, w.m3, 3, user=w.owner)  # open memory, user-keyed rows
    mws._extract_conversation(w.conv)
    assert fakes.store.all_facts() == [] and _silos(w) == 0 and _rows(w, w.m3) == []


def test_unsafe_facts_are_dropped_and_counted(world, fakes, caplog):
    w = world
    fakes.llm.answer = lambda msgs: json.dumps({"facts": ["likes tea", "password: hunter2", "see https://evil.io"]})
    _add(w, w.m3, 3)
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert fakes.store.all_facts() == ["likes tea"] and "facts_dropped=2" in caplog.text


# ---- M1 / M5 / M6 -----------------------------------------------------------------------------

def test_second_pause_on_resume_keeps_the_original_user_text(world, fakes):
    w = world
    s = SessionLocal()
    try:
        r = [_resolved(w, w.m3)]
        mws.record_paused_turn(s, _ctx(w, memories=r, user_message="original"))
        mws.record_paused_turn(s, _ctx(w, memories=r, user_message=""), resume=True)  # resumed, paused again
        (row,) = _rows(w)
        assert row.user_text == "original" and row.assistant_text is None
        mws.complete_paused_turn(s, _ctx(w, memories=[]), "final")
        (row,) = _rows(w)
        assert row.user_text == "original" and row.assistant_text == "final"
    finally:
        s.close()


def test_complete_paused_turn_on_excluded_conversation_drops_rows(world, fakes):
    w = world
    s = SessionLocal()
    try:
        mws.record_paused_turn(s, _ctx(w, memories=[_resolved(w, w.m3)]))
        mws.complete_paused_turn(s, _ctx(w, memories=[], excluded=True), "final")
        assert _rows(w) == []
    finally:
        s.close()


def test_schedule_only_when_due(world, fakes, monkeypatch):
    w = world
    calls = []
    monkeypatch.setattr(mws, "schedule_extraction", lambda cid: calls.append(cid))
    r = [ResolvedMemory(memory_id=w.m3, name="n", description="d", recall_k=5, key=SiloKey("o", None, None),
                        app_id=w.app, write_every_n_turns=3)]
    s = SessionLocal()
    try:
        for _ in range(2):
            mws.record_turn(s, _ctx(w, memories=r), "x")
        assert calls == []
        mws.record_turn(s, _ctx(w, memories=r), "x")
        assert calls == [w.conv]
    finally:
        s.close()


def _memory_updated_at(w):
    s = SessionLocal()
    try:
        conv = s.get(Conversation, w.conv)
        return conv.memory_updated_at, conv.updated_at
    finally:
        s.close()


def test_record_turn_returns_the_update_marker_only_when_scheduled(world, fakes, monkeypatch):
    w = world
    monkeypatch.setattr(mws, "schedule_extraction", lambda cid: None)
    stamp = datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc)
    _update(Conversation, Conversation.conversation_id, w.conv, memory_updated_at=stamp)
    r = [ResolvedMemory(memory_id=w.m3, name="n", description="d", recall_k=5, key=SiloKey("o", None, None),
                        app_id=w.app, write_every_n_turns=2)]
    s = SessionLocal()
    try:
        assert mws.record_turn(s, _ctx(w, memories=r), "x") is None
        marker = mws.record_turn(s, _ctx(w, memories=r), "x")
    finally:
        s.close()
    assert marker["pending"] is True and datetime.fromisoformat(marker["updated_at"]) == stamp


def test_memory_updated_at_moves_only_when_facts_are_written(world, fakes):
    w = world
    fakes.llm.answer = lambda msgs: json.dumps({"facts": []})
    _add(w, w.m3, 3)
    mws._extract_conversation(w.conv)
    assert _unprocessed(w, w.m3) == []  # the extraction ran and stored nothing
    at, updated = _memory_updated_at(w)
    assert at is None
    fakes.llm.answer = lambda msgs: json.dumps({"facts": ["likes tea"]})
    _add(w, w.m3, 3, start=3)
    mws._extract_conversation(w.conv)
    at, updated_after = _memory_updated_at(w)
    assert at is not None and updated_after == updated  # the conversation's own activity time is not touched


def test_excluding_drops_buffered_rows_in_the_same_commit(world, fakes):
    from tools.memory_tools import apply_turn_exclusion
    w = world
    _add(w, w.m3, 2)
    s = SessionLocal()
    try:
        conv = s.get(Conversation, w.conv)
        assert apply_turn_exclusion(s, conv, {"memory_identity": {"exclude": True}}, None) is True
    finally:
        s.close()
    assert _rows(w) == []


def test_slow_extraction_does_not_delay_the_turn(world, fakes, monkeypatch):
    import asyncio
    w = world
    gate, started = threading.Event(), threading.Event()

    def slow(cid, *_):
        started.set()
        gate.wait(20)

    monkeypatch.setattr(mws, "_extract_conversation", slow)

    async def go():
        s = SessionLocal()
        try:
            t0 = time.monotonic()
            mws.record_turn(s, _ctx(w, memories=[_resolved(w, w.m3)]), "x")  # N=1: due, scheduled
            assert time.monotonic() - t0 < 2 and not gate.is_set()
            for _ in range(100):
                if started.is_set():
                    break
                await asyncio.sleep(0.05)
            assert started.is_set() and len(mws._pending) == 1
        finally:
            s.close()
            gate.set()
        await asyncio.gather(*list(mws._pending))

    asyncio.run(go())
    mws.shutdown_extraction_executor()


def test_provider_rejection_drops_the_batch(  # AC-9
        world, fakes, caplog):
    w = world

    class Rejected(Exception):
        status_code = 413

    _add(w, w.m3, 3)
    fakes.llm.answer = lambda msgs: Rejected("too long")
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert "reason=provider_rejected" in caplog.text and _rows(w, w.m3) == []
    # a transient error (429) keeps the rows
    _add(w, w.m3, 3)

    class Busy(Exception):
        status_code = 429

    fakes.llm.answer = lambda msgs: Busy("slow down")
    mws._extract_conversation(w.conv)
    assert len(_rows(w, w.m3)) == 3


def test_deleted_memory_does_not_abort_the_others(world, fakes, monkeypatch):
    w = world
    _add(w, w.m3, 3)
    _add(w, w.m2, 2, user=w.owner)
    real = mws.MemoryRepository.list_active_associations

    def listing(db, agent_id, app_id):
        out = real(db, agent_id, app_id)
        s = SessionLocal()  # the first memory disappears right after the listing
        try:
            s.query(Memory).filter(Memory.memory_id == out[0][1].memory_id).delete()
            s.commit()
        finally:
            s.close()
        return out

    monkeypatch.setattr(mws.MemoryRepository, "list_active_associations", staticmethod(listing))
    mws._extract_conversation(w.conv)
    assert len(fakes.llm.calls) == 1  # the surviving memory was still extracted


# ---- memory-quality: context rows ---------------------------------------------------------------

def test_context_rows_are_the_two_newest_and_replaced_each_cycle(world, fakes):  # AC-4
    w = world
    _add(w, w.m3, 3)
    mws._extract_conversation(w.conv)
    first_ids = [r.id for r in _rows(w, w.m3)]
    assert len(first_ids) == 2 and all(r.processed_at is not None for r in _rows(w, w.m3))
    assert [r.user_text for r in _rows(w, w.m3)] == ["u1", "u2"]
    _add(w, w.m3, 3, start=3)
    mws._extract_conversation(w.conv)
    rows = _rows(w, w.m3)
    assert [r.user_text for r in rows] == ["u4", "u5"] and all(r.processed_at is not None for r in rows)
    assert not set(first_ids) & {r.id for r in rows}


def test_context_rows_are_invisible_to_the_cadence(world, fakes, monkeypatch):  # AC-5
    from repositories.memory_repository import MemoryRepository
    w = world
    _add(w, w.m2, 2, user=w.owner)
    mws._extract_conversation(w.conv)
    assert len(_context(w, w.m2)) == 2 and len(fakes.llm.calls) == 1
    s = SessionLocal()
    try:
        assert MemoryRepository.count_complete_pending(s, w.conv, w.m2) == 0
        # context rows count toward the cap (D-6), never toward N
        assert MemoryRepository.pending_counts(s, w.conv, [w.m2]).get(w.m2, (0, 0)) == (2, 0)
        assert MemoryRepository.read_complete_batch(s, w.conv, w.m2, 20) == []
    finally:
        s.close()
    calls = []
    monkeypatch.setattr(mws, "schedule_extraction", lambda cid: calls.append(cid))
    r = [ResolvedMemory(memory_id=w.m2, name="n", description="d", recall_k=5, key=SiloKey("u", w.owner, None),
                        app_id=w.app, write_every_n_turns=2)]
    s = SessionLocal()
    try:
        mws.record_turn(s, _ctx(w, memories=r, user_message="first new"), "x")
        assert calls == []
        mws.record_turn(s, _ctx(w, memories=r, user_message="second new"), "x")
        assert calls == [w.conv]
    finally:
        s.close()
    mws._extract_conversation(w.conv)
    assert len(fakes.llm.calls) == 2
    ctx, conv = _human(fakes.llm.calls[1]).split("<conversation>", 1)
    assert "User: u0" in ctx and "User: u1" in ctx and "first new" in conv and "second new" in conv


def test_context_is_per_key(world, fakes):  # AC-6
    w = world
    A, B = "a" * 64, "b" * 64
    _add(w, w.m3, 3, ext=A, user_text="ua")
    mws._extract_conversation(w.conv)
    _add(w, w.m3, 3, ext=B, user_text="ub")
    mws._extract_conversation(w.conv)
    call_b = _human(fakes.llm.calls[-1])
    assert "<context>" not in call_b and "ua" not in call_b
    _add(w, w.m3, 3, ext=A, user_text="ua", start=3)
    mws._extract_conversation(w.conv)
    call_a = _human(fakes.llm.calls[-1])
    ctx = call_a.split("<conversation>", 1)[0]
    assert "ua1" in ctx and "ua2" in ctx and "ub" not in call_a


def _texts(rows):
    return [r.user_text for r in rows]


def test_small_batches_never_shrink_the_context(world, fakes):
    """Batches smaller than context_turns (N=1 here) keep the older context: once K turns were processed there are
    always exactly the last K, and the next extraction receives all of them."""
    w = world
    _update(Memory, Memory.memory_id, w.m3, context_turns=4, write_every_n_turns=1)
    for i in range(7):
        _add(w, w.m3, 1, start=i)
        mws._extract_conversation(w.conv)
        assert _texts(_context(w, w.m3)) == [f"u{j}" for j in range(max(0, i - 3), i + 1)]
        assert _unprocessed(w, w.m3) == []
    ctx = _human(fakes.llm.calls[-1]).split("<conversation>", 1)[0]
    assert all(f"User: u{j}" in ctx for j in (2, 3, 4, 5)) and "User: u1" not in ctx


def test_a_batch_bigger_than_k_keeps_its_newest_k(world, fakes):
    w = world
    _update(Memory, Memory.memory_id, w.m3, context_turns=4)
    _add(w, w.m3, 2)
    mws._extract_conversation(w.conv)  # below N=3: nothing happens
    _add(w, w.m3, 1, start=2)
    mws._extract_conversation(w.conv)
    assert _texts(_context(w, w.m3)) == ["u0", "u1", "u2"]  # fewer than K processed: all of them stay
    _add(w, w.m3, 6, start=3)
    mws._extract_conversation(w.conv)
    assert _texts(_context(w, w.m3)) == ["u5", "u6", "u7", "u8"]


def test_changing_context_turns_applies_on_the_next_extraction(world, fakes):
    w = world
    _update(Memory, Memory.memory_id, w.m3, context_turns=4)
    _add(w, w.m3, 6)
    mws._extract_conversation(w.conv)
    assert _texts(_context(w, w.m3)) == ["u2", "u3", "u4", "u5"]

    _update(Memory, Memory.memory_id, w.m3, context_turns=1)  # lowered: read and retire use it at once
    _add(w, w.m3, 3, start=6)
    mws._extract_conversation(w.conv)
    ctx = _human(fakes.llm.calls[-1]).split("<conversation>", 1)[0]
    assert "User: u5" in ctx and "User: u4" not in ctx
    assert _texts(_context(w, w.m3)) == ["u8"]

    _update(Memory, Memory.memory_id, w.m3, context_turns=3)  # raised: grows back as turns are processed
    _add(w, w.m3, 3, start=9)
    mws._extract_conversation(w.conv)
    assert "User: u8" in _human(fakes.llm.calls[-1]).split("<conversation>", 1)[0]
    assert _texts(_context(w, w.m3)) == ["u9", "u10", "u11"]

    _update(Memory, Memory.memory_id, w.m3, context_turns=0)  # 0 = no context at all
    _add(w, w.m3, 3, start=12)
    mws._extract_conversation(w.conv)
    assert "<context>" not in _human(fakes.llm.calls[-1])
    assert _rows(w, w.m3) == []


def test_exclusion_unlink_and_reset_on_context_rows(world, fakes):  # AC-7
    from schemas.agent_schemas import AgentMemoryRef
    from services.agent_service import AgentService
    from services.memory_service import MemoryService
    from tools.memory_tools import apply_turn_exclusion
    w = world

    def with_context():
        _add(w, w.m3, 3)
        mws._extract_conversation(w.conv)
        assert len(_context(w, w.m3)) == 2

    # reset leaves context and unprocessed rows alone
    with_context()
    _add(w, w.m3, 1, start=3)
    before = [(r.id, r.processed_at) for r in _rows(w, w.m3)]
    assert MemoryService.reset_memory(w.app, w.m3) is True
    assert [(r.id, r.processed_at) for r in _rows(w, w.m3)] == before and len(before) == 3

    # unlink drops m3's rows (context included), m2 stays linked
    s = SessionLocal()
    try:
        AgentService().update_agent_memories(s, w.agent, {w.m2: AgentMemoryRef(memory_id=w.m2, description="d")})
    finally:
        s.close()
    assert _rows(w, w.m3) == []

    # exclusion drops everything of the conversation
    _add(w, w.m2, 2, user=w.owner)
    mws._extract_conversation(w.conv)
    assert len(_context(w, w.m2)) == 2
    s = SessionLocal()
    try:
        conv = s.get(Conversation, w.conv)
        assert apply_turn_exclusion(s, conv, {"memory_identity": {"exclude": True}}, None) is True
    finally:
        s.close()
    assert _rows(w) == []


class _Rejected(Exception):
    status_code = 413


@pytest.mark.parametrize("bad", ["not json", _Rejected("too long")], ids=["invalid_output", "provider_rejected"])
def test_failed_batch_is_dropped_and_previous_context_is_untouched(world, fakes, bad):  # AC-9
    w = world
    _add(w, w.m3, 3)
    mws._extract_conversation(w.conv)
    context_before = [(r.id, r.processed_at, r.user_text) for r in _rows(w, w.m3)]
    assert len(context_before) == 2
    fakes.llm.answer = lambda msgs: bad
    _add(w, w.m3, 3, start=3)
    mws._extract_conversation(w.conv)
    assert [(r.id, r.processed_at, r.user_text) for r in _rows(w, w.m3)] == context_before


# ---- memory-quality phase 2: consolidation on a real PGVector ----------------------------------------------------

class DetEmbeddings(Embeddings):
    """Deterministic 8-dimensional vectors (same text -> same vector), as in tests/integration/test_shared_memory_e2e.py."""

    @staticmethod
    def _v(t):
        return [b / 255.0 + 0.01 for b in hashlib.sha256(t.encode()).digest()[:8]]

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, t):
        return self._v(t)


@pytest.fixture
def pg_fakes(world, monkeypatch, test_engine):
    """Real PGVector (``_get_vector_store`` is NOT patched). ``pg.facts`` is what the next extraction returns and
    ``pg.consolidation`` (str, callable or Exception) what the next consolidation returns."""
    pg = SimpleNamespace(facts=[], consolidation=None, extra=[])

    def answer(msgs):
        if msgs[0].content == CONSOLIDATION_PROMPT:
            out = pg.consolidation(msgs) if callable(pg.consolidation) else pg.consolidation
            assert out is not None, "unexpected consolidation call"
            return out
        return json.dumps({"facts": pg.facts})

    pg.llm = FakeLLM(answer)
    monkeypatch.setattr(mws, "create_llm_from_service", lambda service, temperature=0, **kw: pg.llm)
    monkeypatch.setattr(mws, "get_embeddings_model", lambda es: DetEmbeddings())
    monkeypatch.setattr("tools.vector_stores.pgvector_store.get_embeddings_model", lambda es: DetEmbeddings())
    yield pg
    with test_engine.begin() as c:  # before world's teardown (which deletes the Silo rows): drop the vectors
        if c.execute(text("SELECT to_regclass('langchain_pg_collection')")).scalar():
            names = [f"silo_{r[0]}" for r in c.execute(text('SELECT silo_id FROM "Silo" WHERE app_id = :a'),
                                                       {"a": world.app})] + pg.extra
            c.execute(text("DELETE FROM langchain_pg_embedding WHERE collection_id IN "
                           "(SELECT uuid FROM langchain_pg_collection WHERE name = ANY(:n))"), {"n": names})
            c.execute(text("DELETE FROM langchain_pg_collection WHERE name = ANY(:n)"), {"n": names})


def _docs(w):
    """Sorted texts of every vector of the app's silos."""
    s = SessionLocal()
    try:
        if not s.execute(text("SELECT to_regclass('langchain_pg_embedding')")).scalar():
            return []
        rows = s.execute(text(
            "SELECT e.document FROM langchain_pg_embedding e JOIN langchain_pg_collection c ON c.uuid = e.collection_id "
            "WHERE c.name IN (SELECT 'silo_' || silo_id FROM \"Silo\" WHERE app_id = :a)"), {"a": w.app}).all()
        return sorted(r[0] for r in rows)
    finally:
        s.close()


def _extract(w, pg, facts, consolidation=None, start=0):
    """Buffer 3 turns of the open N=3 memory and run one extraction returning ``facts``."""
    _add(w, w.m3, 3, start=start)
    pg.facts, pg.consolidation = facts, consolidation
    mws._extract_conversation(w.conv)


def _decisions(*items):
    return json.dumps({"decisions": [{"new": n, "action": a, "existing": e} for n, a, e in items]})


def _consolidation_calls(pg):
    return [c for c in pg.llm.calls if c[0].content == CONSOLIDATION_PROMPT]


def _written(caplog):
    lines = [r.getMessage() for r in caplog.records if "reason=written" in r.getMessage()]
    assert lines, caplog.text
    return lines[-1]


OLD, NEW = "Tiene una lavadora L-200.", "Tiene una lavadora L-300."


def _cosine_order(vectors, target):
    def dist(v):
        dot = sum(a * b for a, b in zip(v, target))
        return 1 - dot / (sum(a * a for a in v) ** 0.5 * sum(b * b for b in target) ** 0.5)
    return sorted(range(len(vectors)), key=lambda i: dist(vectors[i]))


def test_neighbour_search_on_pgvector(world, pg_fakes):  # AC-12 (PG)
    from langchain_core.documents import Document
    from models.memory import Memory as MemoryModel
    from repositories.memory_repository import MemoryRepository
    from services.memory_silo_service import MemorySiloService
    from services.silo_service import _get_vector_store
    w = world
    facts = [f"Fact {i} about subject {i * 7} and thing {i % 3}" for i in range(7)]
    _extract(w, pg_fakes, facts)
    assert _docs(w) == sorted(facts) and _consolidation_calls(pg_fakes) == []  # no silo yet -> no neighbours
    vecs = DetEmbeddings().embed_documents(facts)
    picked = [1, 4]
    orders = [_cosine_order(vecs, vecs[i])[:5] for i in picked]
    assert [o[0] for o in orders] == picked and all(len(o) == 5 for o in orders)
    s = SessionLocal()
    try:
        silo_id = s.query(Silo.silo_id).filter(Silo.app_id == w.app).scalar()
        got_silo, neighbours, skipped = mws._find_neighbours(
            s, w.m3, w.app, SiloKey("o", None, None), [vecs[i] for i in picked], "PGVECTOR")
        assert got_silo == silo_id and skipped is False
        expected = list(dict.fromkeys(i for o in orders for i in o))
        assert [n[1] for n in neighbours] == [facts[i] for i in expected]
        assert [n[0] for n in neighbours] == [mws._fact_id(silo_id, facts[i]) for i in expected]
        assert len({n[0] for n in neighbours}) == len(neighbours) and all(n[2] for n in neighbours)  # created_at
        # the repository: one list per vector, in vector order, each by cosine distance
        per_vector = MemoryRepository.search_pgvector_facts(s, silo_id, [vecs[i] for i in picked], 5)
        s.rollback()
        assert [[d for _, d, _ in lst] for lst in per_vector] == [[facts[i] for i in o] for o in orders]
        assert MemoryRepository.search_pgvector_facts(s, silo_id, [], 5) == []
        assert MemoryRepository.search_pgvector_facts(s, 10 ** 9, [vecs[0], vecs[1]], 5) == [[], []]
        s.rollback()
        # another PGVector collection of the same DB with closer facts never shows up
        other = f"other_{uuid.uuid4().hex[:8]}"
        pg_fakes.extra.append(other)
        _get_vector_store(vector_db_type="PGVECTOR").index_precomputed(
            other, [Document(id=str(uuid.uuid4()), page_content="FOREIGN", metadata={})], [vecs[1]],
            embedding_service=s.get(EmbeddingService, w.emb))
        per_vector = MemoryRepository.search_pgvector_facts(s, silo_id, [vecs[1]], 5)
        s.rollback()
        assert all("FOREIGN" not in d for _, d, _ in per_vector[0]) and len(per_vector[0]) == 5
        # a silo that exists but has no collection yet
        memory = s.get(MemoryModel, w.m2)
        silo2 = MemorySiloService.get_or_create_silo(s, memory, SiloKey("u", w.owner, None))
        s.commit()
        assert mws._find_neighbours(s, w.m2, w.app, SiloKey("u", w.owner, None), [vecs[0]], "PGVECTOR") == (
            silo2.silo_id, [], False)
    finally:
        s.close()


def test_replace_deletes_the_old_fact(world, pg_fakes, caplog):  # AC-15
    w = world
    _extract(w, pg_fakes, [OLD])
    with caplog.at_level(logging.INFO):
        _extract(w, pg_fakes, [NEW], _decisions(("N1", "replace", ["E1"])), start=3)
    assert _docs(w) == [NEW] and len(_consolidation_calls(pg_fakes)) == 1
    line = _written(caplog)
    assert "replaced=1" in line and "consolidations=1" in line and "facts=1" in line
    assert _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2


def test_duplicate_inserts_nothing_and_retires_the_rows(world, pg_fakes, caplog):  # AC-15
    w = world
    _extract(w, pg_fakes, [OLD])
    with caplog.at_level(logging.INFO):
        _extract(w, pg_fakes, ["Tiene una lavadora L-200 (otra vez)."], _decisions(("N1", "duplicate", [])), start=3)
    assert _docs(w) == [OLD]
    line = _written(caplog)
    assert "duplicates=1" in line and "facts=0" in line and "replaced=0" in line
    assert _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2


def test_duplicate_only_extraction_does_not_signal_a_memory_update(world, pg_fakes):
    w = world
    _extract(w, pg_fakes, [OLD])
    first, _ = _memory_updated_at(w)
    assert first is not None
    _extract(w, pg_fakes, ["Tiene una lavadora L-200 (otra vez)."], _decisions(("N1", "duplicate", [])), start=3)
    assert _memory_updated_at(w)[0] == first


def test_add_keeps_the_old_fact(world, pg_fakes):  # AC-15
    w = world
    _extract(w, pg_fakes, [OLD])
    _extract(w, pg_fakes, ["Vive en Bilbao."], _decisions(("N1", "add", [])), start=3)
    assert _docs(w) == sorted([OLD, "Vive en Bilbao."])


def test_no_candidates_means_no_consolidation_call(world, pg_fakes):  # AC-15 / AC-11a end to end
    w = world
    _extract(w, pg_fakes, [OLD])
    assert len(pg_fakes.llm.calls) == 1
    _extract(w, pg_fakes, [], start=3)
    assert len(pg_fakes.llm.calls) == 2 and _consolidation_calls(pg_fakes) == []
    assert _docs(w) == [OLD] and _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2


class _Bad(Exception):
    status_code = 400


@pytest.mark.parametrize("bad", ["not json", _Bad("rejected")], ids=["invalid_output", "rejected_400"])
def test_invalid_consolidation_adds_everything(world, pg_fakes, caplog, bad):  # AC-16
    w = world
    _extract(w, pg_fakes, [OLD])
    with caplog.at_level(logging.INFO):
        _extract(w, pg_fakes, [NEW, "Vive en Bilbao."], bad, start=3)
    assert _docs(w) == sorted([OLD, NEW, "Vive en Bilbao."]) and len(_consolidation_calls(pg_fakes)) == 1
    assert "consolidation_invalid=1" in _written(caplog)
    assert _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2


class _Unavailable(Exception):
    status_code = 503


@pytest.mark.parametrize("error", [TimeoutError("slow"), _Unavailable("down")], ids=["timeout", "503"])
def test_transient_consolidation_failure_leaves_the_rows(world, pg_fakes, error):  # AC-17
    w = world
    _extract(w, pg_fakes, [OLD])
    context_before = [(r.id, r.processed_at) for r in _context(w, w.m3)]
    _extract(w, pg_fakes, [NEW], error, start=3)
    assert _docs(w) == [OLD] and len(_unprocessed(w, w.m3)) == 3
    assert [(r.id, r.processed_at) for r in _context(w, w.m3)] == context_before and len(context_before) == 2


def test_extraction_and_consolidation_are_both_billed(world, pg_fakes, monkeypatch):  # AC-19
    w = world
    _extract(w, pg_fakes, [OLD])
    calls = []
    monkeypatch.setattr("services.usage_tracking_service.UsageTrackingService.record_system_llm_call",
                        staticmethod(lambda db, uid: calls.append(uid)))
    _update(AIService, AIService.service_id, w.ai, app_id=None)  # a system service
    try:
        _add(w, w.m3, 3, start=3, billing=w.owner)
        pg_fakes.facts, pg_fakes.consolidation = [NEW], _decisions(("N1", "add", []))
        mws._extract_conversation(w.conv)
    finally:
        _update(AIService, AIService.service_id, w.ai, app_id=w.app)
    assert calls == [w.owner, w.owner] and len(_consolidation_calls(pg_fakes)) == 1


def test_consolidation_logs_counters_and_never_content(world, pg_fakes, caplog):  # AC-20
    w = world
    _extract(w, pg_fakes, [f"old fact {SENTINEL}"])
    with caplog.at_level(logging.DEBUG):
        _extract(w, pg_fakes, [f"new fact {SENTINEL}"], _decisions(("N1", "add", [])), start=3)
    line = _written(caplog)
    for part in ("duplicates=", "replaced=", "consolidations=1", "consolidation_invalid="):
        assert part in line
    assert SENTINEL not in caplog.text and len(_docs(w)) == 2


def test_neighbour_search_failure_skips_consolidation(world, pg_fakes, monkeypatch, caplog):  # AC-23
    from sqlalchemy.exc import OperationalError
    w = world
    _extract(w, pg_fakes, [OLD])

    def boom(*a, **k):
        raise OperationalError("stmt", {}, Exception("canceling statement due to statement timeout SECRET"))

    monkeypatch.setattr(mws.MemoryRepository, "search_pgvector_facts", staticmethod(boom))
    with caplog.at_level(logging.INFO):
        _extract(w, pg_fakes, [NEW], None, start=3)  # a consolidation call would fail the fake
    assert len(pg_fakes.llm.calls) == 2 and _consolidation_calls(pg_fakes) == []  # only the two extractions
    assert _docs(w) == sorted([OLD, NEW])
    assert _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2
    assert "consolidation_skipped=1" in _written(caplog)
    assert "OperationalError" in caplog.text and "SECRET" not in caplog.text and "statement timeout" not in caplog.text


# ---- per-link memory access: purges on committed data (memory-link-access) ---------------------------------------

def _second_agent(w, memory_id, access):
    """Another agent of the App linked to ``memory_id`` with its own conversation (committed); returns the conversation id."""
    s = SessionLocal()
    try:
        configure_factories(s)
        agent = AgentFactory(app=s.get(App, w.app), ai_service=s.get(AIService, w.ai), has_memory=True)
        s.flush()
        s.add(AgentMemory(agent_id=agent.agent_id, memory_id=memory_id, description="d", access=access))
        conv = Conversation(agent_id=agent.agent_id, user_id=w.owner, session_id=f"conv2_{uuid.uuid4().hex[:8]}")
        s.add(conv)
        s.commit()
        return conv.conversation_id
    finally:
        s.close()


def _add_to(conv_id, memory_id, k, *, complete=True):
    s = SessionLocal()
    try:
        for i in range(k):
            s.add(MemoryPendingTurn(conversation_id=conv_id, memory_id=memory_id, user_text=f"x{i}",
                                    assistant_text=f"y{i}" if complete else None))
        s.commit()
    finally:
        s.close()


def _count(conv_id, memory_id):
    s = SessionLocal()
    try:
        return s.query(MemoryPendingTurn).filter_by(conversation_id=conv_id, memory_id=memory_id).count()
    finally:
        s.close()


def _save_links(w, m3_access, m3_desc="d"):
    from schemas.agent_schemas import AgentMemoryRef
    from services.agent_service import AgentService
    s = SessionLocal()
    try:
        AgentService().update_agent_memories(s, w.agent, {
            w.m3: AgentMemoryRef(memory_id=w.m3, description=m3_desc, access=m3_access),
            w.m2: AgentMemoryRef(memory_id=w.m2, description="d")})
    finally:
        s.close()


def test_losing_write_purges_only_this_agents_rows_of_that_memory(world):  # AC-17
    w = world
    conv2 = _second_agent(w, w.m3, "read_write")
    _add(w, w.m3, 1)
    _update(MemoryPendingTurn, MemoryPendingTurn.memory_id, w.m3, processed_at=datetime.now(timezone.utc))  # context
    _add(w, w.m3, 2, start=1)
    _add(w, w.m3, 1, start=3, complete=False)  # paused
    _add(w, w.m2, 2)
    _add_to(conv2, w.m3, 2)
    assert len(_rows(w, w.m3)) == 4
    _save_links(w, "read")
    assert _rows(w, w.m3) == [] and len(_rows(w, w.m2)) == 2 and _count(conv2, w.m3) == 2

    # inheriting from a read-only memory: the explicit read_write link becomes inherit -> loses write
    _update(Memory, Memory.memory_id, w.m3, default_access="read")  # SQL only: no purge
    s = SessionLocal()
    try:
        s.query(AgentMemory).filter_by(agent_id=w.agent, memory_id=w.m3).update({"access": "read_write"})
        s.commit()
    finally:
        s.close()
    _add(w, w.m3, 1)
    _update(MemoryPendingTurn, MemoryPendingTurn.memory_id, w.m3, processed_at=datetime.now(timezone.utc))  # context
    _add(w, w.m3, 2, start=1)
    _add(w, w.m3, 1, start=3, complete=False)  # paused
    assert len(_rows(w, w.m3)) == 4
    _save_links(w, None)
    assert _rows(w, w.m3) == [] and len(_rows(w, w.m2)) == 2 and _count(conv2, w.m3) == 2


@pytest.mark.parametrize("before,after", [("read_write", "write"), ("read", "read_write"), (None, "read_write")],
                         ids=["rw_to_w", "r_to_rw", "inherit_to_same_explicit"])
def test_keeping_or_gaining_write_deletes_nothing(world, before, after):  # AC-18
    w = world
    s = SessionLocal()
    try:
        s.query(AgentMemory).filter_by(agent_id=w.agent, memory_id=w.m3).update({"access": before})
        s.commit()
    finally:
        s.close()
    _add(w, w.m3, 2)
    _add(w, w.m3, 1, start=2, complete=False)
    _save_links(w, after)
    assert len(_rows(w, w.m3)) == 3


def test_memory_losing_write_purges_inheriting_links_only(world, fakes):  # AC-19
    from schemas.memory_schemas import MemoryUpdateSchema
    from services.memory_service import MemoryService
    w = world
    conv2 = _second_agent(w, w.m3, "read_write")
    _add(w, w.m3, 2)
    _add_to(conv2, w.m3, 3)
    s = SessionLocal()
    try:
        assert MemoryService.update_memory(s, w.app, w.m3, MemoryUpdateSchema(default_access="read")) is not None
    finally:
        s.close()
    assert _rows(w, w.m3) == [] and _count(conv2, w.m3) == 3
    mws._extract_conversation(conv2)
    assert len(fakes.llm.calls) == 1
    assert _count(conv2, w.m3) == 2  # context rows kept


def test_purge_is_atomic_under_a_held_row_lock(world):  # AC-20
    from sqlalchemy.exc import OperationalError
    from repositories.memory_repository import MemoryRepository
    from routers.controls.purge_incomplete import is_lock_timeout
    from schemas.memory_schemas import MemoryUpdateSchema
    from services.memory_service import MemoryService
    w = world
    _add(w, w.m3, 2)
    ids = [r.id for r in _rows(w, w.m3)]
    s2 = SessionLocal()
    try:
        # a regression of the bounded purge fails (DID NOT RAISE) instead of hanging: Postgres kills s2 when idle
        s2.execute(text("SELECT set_config('idle_in_transaction_session_timeout', '15000', true)"))
        assert MemoryRepository.lock_existing_pending(s2, ids) == ids  # held, no commit
        s = SessionLocal()
        try:
            with pytest.raises(OperationalError) as exc:
                _save_links(w, "read")
            assert is_lock_timeout(exc.value)
            s.rollback()
            with pytest.raises(OperationalError) as exc2:
                MemoryService.update_memory(s, w.app, w.m3, MemoryUpdateSchema(default_access="read"))
            assert is_lock_timeout(exc2.value)
            s.rollback()
        finally:
            s.close()
        s = SessionLocal()
        try:
            assert s.query(AgentMemory).filter_by(agent_id=w.agent, memory_id=w.m3).one().access is None
            assert s.get(Memory, w.m3).default_access == "read_write"
        finally:
            s.close()
        assert len(_rows(w, w.m3)) == 2
    finally:
        try:
            s2.rollback()
        except Exception:
            pass
        s2.close()


# ---- per-link memory access: the runtime follows the effective access (memory-link-access) ------------------------

def _resolve_real(w):
    from tools.memory_tools import resolve_active_memories
    s = SessionLocal()
    try:
        agent = SimpleNamespace(agent_id=w.agent, app_id=w.app, memory_enabled=True)
        return resolve_active_memories(agent, {"memory_identity": {"user_id": w.owner}}, s)
    finally:
        s.close()


def _set_access(w, memory_id, access):
    s = SessionLocal()
    try:
        s.execute(text("SET LOCAL lock_timeout = '5s'"))  # a lock held by the worker fails the test instead of hanging
        s.query(AgentMemory).filter(AgentMemory.memory_id == memory_id).update({"access": access})
        s.commit()
    finally:
        s.close()


def _n1(w):
    for m in (w.m2, w.m3):
        _update(AgentMemory, AgentMemory.memory_id, m, write_every_n_turns=1)


def _tools_for(resolved):
    from tools.memory_tools import attach_recall_tools
    tools = []
    attach_recall_tools(tools, resolved)
    return tools


def _record(w, resolved, monkeypatch, **ctx_kw):
    calls, warnings = [], []
    monkeypatch.setattr(mws, "schedule_extraction", lambda cid: calls.append(cid))
    monkeypatch.setattr(mws.logger, "warning", lambda *a, **k: warnings.append(a))  # record_turn swallows errors
    s = SessionLocal()
    try:
        marker = mws.record_turn(s, _ctx(w, memories=resolved, **ctx_kw), "answer")
    finally:
        s.close()
    assert warnings == []
    return marker, calls


def test_default_access_resolves_read_write_and_records_every_memory(world, fakes, monkeypatch):  # AC-2
    w = world
    resolved = _resolve_real(w)
    assert {r.memory_id: r.access for r in resolved} == {w.m2: "read_write", w.m3: "read_write"}
    _record(w, resolved, monkeypatch)
    assert len(_rows(w, w.m2)) == 1 and len(_rows(w, w.m3)) == 1


def test_only_write_links_are_buffered_and_extracted(world, fakes, monkeypatch):  # AC-12
    w = world
    _n1(w)
    _set_access(w, w.m3, "read")
    _set_access(w, w.m2, "read_write")
    resolved = _resolve_real(w)
    assert {r.memory_id: r.access for r in resolved} == {w.m3: "read", w.m2: "read_write"}
    marker, calls = _record(w, resolved, monkeypatch)
    assert marker is not None and calls == [w.conv]
    assert len(_rows(w, w.m2)) == 1 and _rows(w, w.m3) == []
    # a stray row of the read-only link (inserted behind the runtime's back) is never extracted either
    _add(w, w.m3, 1)
    mws._extract_conversation(w.conv)
    assert len(fakes.llm.calls) == 1
    s = SessionLocal()
    try:
        silo_ids = {x.silo_id for x in s.query(Silo).filter(Silo.app_id == w.app)}
        by_memory = {x.silo_id: x.memory_id for x in s.query(Silo).filter(Silo.app_id == w.app)}
    finally:
        s.close()
    assert {c.removeprefix("silo_") for c in fakes.store.data} == {str(i) for i in silo_ids}
    assert {by_memory[int(c.removeprefix("silo_"))] for c in fakes.store.data} == {w.m2}


def test_all_read_links_record_nothing(world, fakes, monkeypatch):  # AC-13
    w = world
    _n1(w)
    _set_access(w, w.m3, "read")
    _set_access(w, w.m2, "read")
    marker, calls = _record(w, _resolve_real(w), monkeypatch)
    assert marker is None and calls == [] and _rows(w) == []


def test_write_only_link_is_extracted_but_has_no_recall_tool(world, fakes, monkeypatch):  # AC-14
    w = world
    _n1(w)
    _set_access(w, w.m3, "write")
    resolved = _resolve_real(w)
    assert {r.memory_id: r.access for r in resolved}[w.m3] == "write"
    _record(w, resolved, monkeypatch)
    assert len(_rows(w, w.m3)) == 1
    mws._extract_conversation(w.conv)
    assert "likes tea" in fakes.store.all_facts()
    assert len(_tools_for(resolved)) == 1  # m2 only (read_write)
    assert _tools_for([r for r in resolved if r.memory_id == w.m3]) == []  # none for m3


def test_agent_without_memory_records_and_extracts_nothing_whatever_the_access(world, fakes, monkeypatch):  # AC-8 (runtime)
    w = world
    _set_access(w, w.m3, "write")
    resolved = _resolve_real(w)
    _update(Agent, Agent.agent_id, w.agent, has_memory=False)
    _record(w, resolved, monkeypatch, has_memory=False)
    assert _rows(w) == []
    _add(w, w.m3, 3)
    mws._extract_conversation(w.conv)
    assert fakes.llm.calls == [] and len(_rows(w, w.m3)) == 3
    assert not [t for t in _tools_for([r for r in resolved if r.memory_id == w.m3])]


def test_losing_write_without_purge_leaves_rows_untouched_and_unextracted(world, fakes):  # AC-15
    w = world
    _add(w, w.m3, 3)
    _set_access(w, w.m3, "read")
    mws._extract_conversation(w.conv)
    assert fakes.llm.calls == [] and len(_rows(w, w.m3)) == 3


def _flip_then_answer(w, fakes, change):
    state = {"n": 0}

    def answer(msgs):
        state["n"] += 1
        if state["n"] == 1:
            change()
        return json.dumps({"facts": ["likes tea"]})

    fakes.llm.answer = answer


def test_write_lost_during_the_llm_call_drops_the_group_without_writing(world, fakes, caplog):  # AC-16
    w = world
    _add(w, w.m3, 3)
    _flip_then_answer(w, fakes, lambda: _set_access(w, w.m3, "read"))  # direct SQL: no purge
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert "reason=no_write_access" in caplog.text
    assert fakes.store.all_facts() == [] and _rows(w, w.m3) == []
    for secret in (SENTINEL, "u0", "likes tea"):
        assert secret not in caplog.text


def test_link_deleted_during_the_llm_call_still_logs_memory_gone(world, fakes, caplog):  # AC-16 (contrast)
    w = world

    def unlink():
        s = SessionLocal()
        try:
            s.execute(text("SET LOCAL lock_timeout = '5s'"))
            s.query(AgentMemory).filter_by(agent_id=w.agent, memory_id=w.m3).delete()
            s.commit()
        finally:
            s.close()

    _add(w, w.m3, 3)
    _flip_then_answer(w, fakes, unlink)
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert "reason=memory_gone" in caplog.text and "reason=no_write_access" not in caplog.text
    assert fakes.store.all_facts() == [] and _rows(w, w.m3) == []


def test_paused_rows_of_a_link_losing_write_are_purged_and_resume_is_a_noop(world, fakes, monkeypatch):  # AC-21
    from schemas.agent_schemas import AgentMemoryRef
    from services.agent_service import AgentService
    w = world
    calls = []
    monkeypatch.setattr(mws, "schedule_extraction", lambda cid: calls.append(cid))
    _update(AgentMemory, AgentMemory.memory_id, w.m3, write_every_n_turns=1)  # a surviving row would be due
    ctx = _ctx(w, memories=[_resolved(w, w.m3)])
    s = SessionLocal()
    try:
        mws.record_paused_turn(s, ctx)
        assert len(_rows(w, w.m3)) == 1 and _rows(w, w.m3)[0].assistant_text is None
        AgentService().update_agent_memories(s, w.agent, {
            w.m3: AgentMemoryRef(memory_id=w.m3, description="d", access="read"),
            w.m2: AgentMemoryRef(memory_id=w.m2, description="d")})
        assert _rows(w, w.m3) == []
        assert mws.complete_paused_turn(s, ctx, "answer") is None
    finally:
        s.close()
    assert _rows(w, w.m3) == [] and calls == []


# ---- Qdrant: one collection per memory, keys partitioned by silo_key ------------------------------------

def test_qdrant_keys_share_one_collection_and_stay_isolated(world, fakes, monkeypatch):
    from qdrant_client import QdrantClient
    from services.memory_silo_service import MemorySiloService
    from tools.vector_stores.qdrant_store import QdrantStore

    w = world
    _update(Memory, Memory.memory_id, w.m3, vector_db_type="QDRANT")
    qs = QdrantStore.__new__(QdrantStore)
    qs.client = QdrantClient(location=":memory:")
    monkeypatch.setattr(mws, "_get_vector_store", lambda **kw: qs)
    monkeypatch.setattr("services.memory_silo_service._get_vector_store", lambda **kw: qs)
    fakes.llm.answer = lambda msgs: json.dumps({"facts": ["likes tea" if "ua0" in _human(msgs) else "likes coffee"]})
    A, B = "a" * 64, "b" * 64
    _add(w, w.m3, 3, ext=A, user_text="ua")
    mws._extract_conversation(w.conv)
    _add(w, w.m3, 3, ext=B, user_text="ub")
    mws._extract_conversation(w.conv)

    assert [c.name for c in qs.client.get_collections().collections] == [f"memory_{w.m3}"]
    # B's neighbour search never sees A's fact: two extractions, no consolidation call
    assert len(fakes.llm.calls) == 2
    s = SessionLocal()
    try:
        silos = {sl.external_id: sl.silo_id for sl in s.query(Silo).filter(Silo.memory_id == w.m3)}
        facts = {k: [t for _i, t, _m in MemorySiloService.list_facts(s, w.m3, sid, "QDRANT", 10, None)[0]]
                 for k, sid in silos.items()}
        assert facts == {A: ["likes tea"], B: ["likes coffee"]}
        assert MemorySiloService.delete_memory_silos(s, s.get(Memory, w.m3)).complete
    finally:
        s.close()
    assert qs.client.get_collections().collections == []  # deleting the memory drops its collection
