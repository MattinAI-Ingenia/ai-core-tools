"""Idle flush / context retention sweep (``services/memory_sweep_worker.py``) and the 200-row buffer cap.

The test database is shared by the whole session: candidates are always filtered to this test's conversations and
assertions look only at this test's rows. Anything that calls the real ``sweep_once()`` turns the kill switch off or
restricts the flush to the test's own conversations, so no other test's rows reach real LLM/embedding clients.
"""
import asyncio
import logging
import threading
import time
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import select, text

from db.database import SessionLocal, engine
from models.agent import Agent
from models.ai_service import AIService
from models.app import App
from models.conversation import Conversation
from models.memory import AgentMemory, Memory, MemoryPendingTurn
from repositories.memory_repository import MemoryRepository
from services import memory_sweep_worker
from services import memory_write_service as mws
from services.memory_sweep_worker import SWEEP_LOCK_KEY
from tests.factories import AgentFactory, configure_factories
from tests.integration.services.test_memory_write_service import (  # noqa: F401  (fixtures are used by name)
    SENTINEL, FakeLLM, _add, _context, _ctx, _propagate_logs, _resolved, _rows, _unprocessed, _update, fakes, world,
)

pytestmark = pytest.mark.integration

H = timedelta(hours=1)
DAY = timedelta(days=1)


def _now():
    return datetime.now(timezone.utc)


def _seed(conv, memory_id, *, ctx=0, complete=0, paused=0, age=timedelta(0), ext=None):
    """Insert buffer rows of one pair with ``create_date`` = now - age: ``ctx`` context rows (processed), ``complete``
    pending completed turns and ``paused`` turns waiting for approval."""
    stamp = _now() - age
    s = SessionLocal()
    try:
        for kind, n in (("ctx", ctx), ("complete", complete), ("paused", paused)):
            for i in range(n):
                s.add(MemoryPendingTurn(
                    conversation_id=conv, memory_id=memory_id, external_id=ext, user_text=f"{kind}{i}",
                    assistant_text=None if kind == "paused" else f"a{i}",
                    processed_at=stamp if kind == "ctx" else None, create_date=stamp))
        s.commit()
    finally:
        s.close()


def _age(conv, age):
    """Move every row of a conversation to now - age."""
    _update(MemoryPendingTurn, MemoryPendingTurn.conversation_id, conv, create_date=_now() - age)


def _of(conv):
    return SimpleNamespace(conv=conv)


def _new_conv(w, agent_id=None):
    s = SessionLocal()
    try:
        c = Conversation(agent_id=agent_id or w.agent, user_id=w.owner, session_id=f"extra_{time.monotonic_ns()}")
        s.add(c)
        s.commit()
        return c.conversation_id
    finally:
        s.close()


def _other_agent_conv(w, **link):
    """Another agent of the same App with the same memory (``w.m3``) linked with ``link`` overrides, plus its conversation."""
    s = SessionLocal()
    try:
        configure_factories(s)
        agent = AgentFactory(app=s.get(App, w.app), ai_service=s.get(AIService, w.ai), has_memory=True)
        s.flush()
        s.add(AgentMemory(agent_id=agent.agent_id, memory_id=w.m3, description="d", **link))
        conv = Conversation(agent_id=agent.agent_id, user_id=w.owner, session_id=f"other_{time.monotonic_ns()}")
        s.add(conv)
        s.commit()
        return conv.conversation_id
    finally:
        s.close()


def _candidates(*convs):
    s = SessionLocal()
    try:
        pairs = MemoryRepository.list_idle_flush_candidates(s)
        s.rollback()
    finally:
        s.close()
    return [p for p in pairs if p[0] in convs]


def _expire_all():
    """Run the retention batches the way ``sweep_once`` does (without the lock and the flush phase)."""
    while memory_sweep_worker._expire_batch() >= memory_sweep_worker._BATCH:
        pass


def _delete_link(w):
    s = SessionLocal()
    try:
        s.query(AgentMemory).filter(AgentMemory.memory_id == w.m3).delete()
        s.commit()
    finally:
        s.close()


# Each way a pair stops being flushable (AC-19) / stays subject to retention anyway (AC-13).
BREAKERS = {
    "excluded": lambda w: _update(Conversation, Conversation.conversation_id, w.conv, memory_excluded=True),
    "agent_without_memory": lambda w: _update(Agent, Agent.agent_id, w.agent, has_memory=False),
    "memory_disabled": lambda w: _update(Agent, Agent.agent_id, w.agent, memory_enabled=False),
    "link_deleted": _delete_link,
    "link_read_only": lambda w: _update(AgentMemory, AgentMemory.memory_id, w.m3, access="read"),
    "default_read_only": lambda w: _update(Memory, Memory.memory_id, w.m3, default_access="read"),
}


@pytest.fixture
def kill_switch_on(monkeypatch):
    monkeypatch.delenv("AICT_AGENT_MEMORY_ENABLED", raising=False)


@pytest.fixture
def no_flush(monkeypatch):
    """Retention-only sweeps: the kill switch off keeps the flush phase away from every other test's rows."""
    monkeypatch.setenv("AICT_AGENT_MEMORY_ENABLED", "false")


@pytest.fixture(autouse=True)
def _clean_executor():
    yield
    mws.shutdown_extraction_executor()


def test_sweep_queries_run_and_lock_is_released(test_engine, no_flush):
    s = SessionLocal()
    try:
        assert isinstance(MemoryRepository.list_idle_flush_candidates(s), list)
        s.rollback()
        assert isinstance(MemoryRepository.delete_expired_context(s, 10), int)
        s.rollback()
    finally:
        s.close()

    assert asyncio.run(memory_sweep_worker.sweep_once()) is True

    lock = MemoryRepository.try_session_lock(engine, SWEEP_LOCK_KEY)
    assert lock is not None
    MemoryRepository.release_session_lock(lock, SWEEP_LOCK_KEY)


# ---- retention ---------------------------------------------------------------------------------

def test_retention_deletes_only_context_rows(world):  # AC-11
    w = world
    _seed(w.conv, w.m3, ctx=2, complete=2, paused=1, age=10 * DAY)
    before = {r.id for r in _rows(w, w.m3) if r.processed_at is None}
    _expire_all()
    rows = _rows(w, w.m3)
    assert {r.id for r in rows} == before and len(rows) == 3 and all(r.processed_at is None for r in rows)


def test_retention_uses_the_effective_days_of_each_link(world):  # AC-12
    w = world
    inheriting = w.conv  # memory: 7 days
    overriding = _other_agent_conv(w, context_retention_days=30)
    for conv in (inheriting, overriding):
        _seed(conv, w.m3, ctx=2, age=10 * DAY)
    _expire_all()
    assert _rows(_of(inheriting), w.m3) == []
    assert len(_rows(_of(overriding), w.m3)) == 2


@pytest.mark.parametrize("case", ["kill_switch", *BREAKERS])
def test_retention_ignores_the_flush_conditions(world, monkeypatch, case):  # AC-13
    w = world
    _seed(w.conv, w.m3, ctx=2, age=10 * DAY)
    if case == "kill_switch":
        monkeypatch.setenv("AICT_AGENT_MEMORY_ENABLED", "false")
    else:
        BREAKERS[case](w)
    _expire_all()
    assert _rows(w, w.m3) == []


def test_retention_runs_in_batches_until_done(world, monkeypatch, no_flush):  # AC-14
    w = world
    stamp = _now() - 10 * DAY
    s = SessionLocal()
    try:
        s.execute(MemoryPendingTurn.__table__.insert(), [
            dict(conversation_id=w.conv, memory_id=w.m3, user_text="u", assistant_text="a", processed_at=stamp,
                 create_date=stamp) for _ in range(2500)])
        s.commit()
    finally:
        s.close()
    calls = []
    real = MemoryRepository.delete_expired_context

    def counting(db, batch):
        calls.append(batch)
        return real(db, batch)

    monkeypatch.setattr(MemoryRepository, "delete_expired_context", staticmethod(counting))
    assert asyncio.run(memory_sweep_worker.sweep_once()) is True
    assert len(calls) >= 3 and _rows(w, w.m3) == []


def test_retention_skips_locked_rows_without_waiting(world):  # AC-14
    w = world
    _seed(w.conv, w.m3, ctx=3, age=10 * DAY)
    locked = _rows(w, w.m3)[0].id
    s2 = SessionLocal()
    try:
        s2.execute(select(MemoryPendingTurn.id).where(MemoryPendingTurn.id == locked).with_for_update())
        memory_sweep_worker._expire_batch()  # without SKIP LOCKED it would hit the 2 s lock_timeout and raise
        assert [r.id for r in _rows(w, w.m3)] == [locked]
    finally:
        s2.rollback()
        s2.close()
    memory_sweep_worker._expire_batch()
    assert _rows(w, w.m3) == []


def test_recent_activity_keeps_the_context(world):  # AC-15
    w = world
    _seed(w.conv, w.m3, ctx=2, age=10 * DAY)
    _seed(w.conv, w.m3, complete=1)  # a fresh turn in the same pair
    _expire_all()
    assert len(_context(w, w.m3)) == 2 and len(_unprocessed(w, w.m3)) == 1


# ---- idle flush candidates ---------------------------------------------------------------------

def test_candidate_only_after_the_idle_hours(world):  # AC-17
    w = world
    _seed(w.conv, w.m3, complete=2, age=timedelta(minutes=30))
    assert _candidates(w.conv) == []
    _age(w.conv, 2 * H)
    assert _candidates(w.conv) == [(w.conv, w.m3)]


@pytest.mark.parametrize("memory_hours,link_hours,age,expected", [
    (1, 3, 2 * H, False),   # the link's 3 h wins over the memory's 1 h
    (1, 3, 4 * H, True),
    (0, None, 100 * H, False),  # memory off
    (1, 0, 100 * H, False),     # link off over a memory that is on
    (0, 2, 3 * H, True),        # link on over a memory that is off
])
def test_effective_idle_hours(world, memory_hours, link_hours, age, expected):  # AC-18
    w = world
    _update(Memory, Memory.memory_id, w.m3, idle_flush_hours=memory_hours)
    _update(AgentMemory, AgentMemory.memory_id, w.m3, idle_flush_hours=link_hours)
    _seed(w.conv, w.m3, complete=3, age=age)
    assert (_candidates(w.conv) == [(w.conv, w.m3)]) is expected


@pytest.mark.parametrize("how", list(BREAKERS))
def test_not_a_candidate_when(world, how):  # AC-19
    w = world
    _seed(w.conv, w.m3, complete=2, age=2 * H)
    assert _candidates(w.conv) == [(w.conv, w.m3)]  # control: eligible before the change
    BREAKERS[how](w)
    assert _candidates(w.conv) == []


@pytest.mark.parametrize("rows", [dict(paused=2), dict(ctx=2)], ids=["only_paused", "only_context"])
def test_not_a_candidate_without_completed_pending_turns(world, rows):  # AC-19
    w = world
    _seed(w.conv, w.m3, age=2 * H, **rows)
    assert _candidates(w.conv) == []


def test_candidates_come_oldest_activity_first(world):  # AC-19 (order)
    w = world
    older = _new_conv(w)
    _seed(w.conv, w.m3, complete=1, age=3 * H)
    _seed(older, w.m3, complete=1, age=5 * H)
    assert _candidates(w.conv, older) == [(older, w.m3), (w.conv, w.m3)]


# ---- flush through the extraction ----------------------------------------------------------------

def test_forced_flush_extracts_below_the_cadence_and_logs_idle(world, fakes, caplog):  # AC-16 / AC-28
    w = world
    fakes.llm.answer = lambda msgs: '{"facts": ["fact %s"]}' % SENTINEL
    ext = "e" * 64
    _add(w, w.m3, 2, user_text=SENTINEL, ext=ext)  # N=3 and only 2 turns
    _age(w.conv, 2 * H)
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv, frozenset({w.m3}))
    assert fakes.store.all_facts() == [f"fact {SENTINEL}"]
    assert _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2
    assert "reason=written trigger=idle" in caplog.text
    assert SENTINEL not in caplog.text and ext not in caplog.text


def test_only_forced_memories_use_the_idle_threshold(world, fakes, caplog):  # AC-20
    w = world
    _add(w, w.m3, 1)
    _add(w, w.m2, 1, user=w.owner)  # N=2
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv, frozenset({w.m3}))
    assert len(fakes.llm.calls) == 1 and _unprocessed(w, w.m3) == [] and len(_unprocessed(w, w.m2)) == 1
    assert any("reason=below_threshold" in ln and f"memory_id={w.m2} " in ln for ln in caplog.text.splitlines())
    _add(w, w.m2, 1, user=w.owner, start=1)  # now N is reached: the normal check passes
    mws._extract_conversation(w.conv, frozenset({w.m3}))
    assert len(fakes.llm.calls) == 2 and _unprocessed(w, w.m2) == []


def test_turns_left_by_a_saturated_trigger_are_flushed_and_failures_are_retried(world, fakes):  # AC-21
    w = world
    _add(w, w.m3, 5)  # >= N completed turns nobody extracted (e.g. the turn trigger was saturated)
    _age(w.conv, 2 * H)
    assert _candidates(w.conv) == [(w.conv, w.m3)]
    fakes.llm.answer = lambda msgs: RuntimeError("boom")
    mws._extract_conversation(w.conv, frozenset({w.m3}))
    assert len(_unprocessed(w, w.m3)) == 5 and fakes.store.all_facts() == []
    fakes.llm.answer = FakeLLM().answer
    mws._extract_conversation(w.conv, frozenset({w.m3}))
    assert _unprocessed(w, w.m3) == [] and fakes.store.all_facts() == ["likes tea"]


def test_flush_skips_a_pair_whose_lease_is_taken(world, fakes, caplog):  # AC-24
    w = world
    _add(w, w.m3, 2)
    s = SessionLocal()
    lease = MemoryRepository.try_acquire_lease(s, w.conv, w.m3)
    try:
        assert lease is not None
        with caplog.at_level(logging.INFO):
            mws._extract_conversation(w.conv, frozenset({w.m3}))
    finally:
        if lease is not None:
            MemoryRepository.release_lease(lease, w.conv, w.m3)
        s.close()
    assert "reason=claimed_elsewhere trigger=idle" in caplog.text
    assert fakes.llm.calls == [] and len(_unprocessed(w, w.m3)) == 2


def test_flush_with_a_retired_llm_keeps_the_rows_every_time(world, fakes, caplog):  # AC-25
    w = world
    _add(w, w.m3, 2)
    _update(AIService, AIService.service_id, w.ai, end_of_service_at=datetime.utcnow() - DAY)
    try:
        with caplog.at_level(logging.INFO):
            for _ in range(2):
                mws._extract_conversation(w.conv, frozenset({w.m3}))
    finally:
        _update(AIService, AIService.service_id, w.ai, end_of_service_at=None)
    assert caplog.text.count("reason=extraction_llm_retired trigger=idle") == 2
    assert fakes.llm.calls == [] and len(_unprocessed(w, w.m3)) == 2


def test_full_sweep_flushes_and_logs_one_line(world, fakes, kill_switch_on, monkeypatch, caplog):  # AC-16 / AC-28
    w = world
    _seed(w.conv, w.m3, complete=2, age=2 * H)
    real = MemoryRepository.list_idle_flush_candidates
    monkeypatch.setattr(MemoryRepository, "list_idle_flush_candidates",
                        staticmethod(lambda db: [p for p in real(db) if p[0] == w.conv]))
    with caplog.at_level(logging.INFO):
        assert asyncio.run(memory_sweep_worker.sweep_once()) is True
    assert fakes.store.all_facts() == ["likes tea"] and _unprocessed(w, w.m3) == []
    assert caplog.text.count("memory sweep: flushed=1") == 1 and caplog.text.count("memory sweep:") == 1
    assert "reason=written trigger=idle" in caplog.text


# ---- sweep lock and shutdown ---------------------------------------------------------------------

def test_sweep_does_nothing_while_another_process_holds_the_lock(world, no_flush, caplog):  # AC-7
    w = world
    _seed(w.conv, w.m3, ctx=2, age=10 * DAY)
    lock = MemoryRepository.try_session_lock(engine, SWEEP_LOCK_KEY)
    try:
        assert lock is not None
        with caplog.at_level(logging.INFO):
            assert asyncio.run(memory_sweep_worker.sweep_once()) is False
    finally:
        if lock is not None:
            MemoryRepository.release_session_lock(lock, SWEEP_LOCK_KEY)
    assert len(_context(w, w.m3)) == 2 and "memory sweep:" not in caplog.text


def test_lock_holder_is_idle_while_the_sweep_works(test_engine, no_flush, monkeypatch):  # AC-8
    sql = text("SELECT a.state FROM pg_locks l JOIN pg_stat_activity a USING (pid) "
               "WHERE l.locktype = 'advisory' AND l.classid = :hi AND l.objid = :lo AND l.objsubid = 1")
    states = []

    def peek():
        s = SessionLocal()
        try:
            states.extend(s.execute(sql, {"hi": SWEEP_LOCK_KEY >> 32, "lo": SWEEP_LOCK_KEY & 0xFFFFFFFF}).scalars())
        finally:
            s.close()
        return 0

    monkeypatch.setattr(memory_sweep_worker, "_expire_batch", peek)
    assert asyncio.run(memory_sweep_worker.sweep_once()) is True
    assert states == ["idle"]


def test_stopping_the_worker_mid_sweep_releases_the_lock(test_engine, no_flush, monkeypatch):  # AC-9
    started = threading.Event()

    def slow_batch():
        started.set()
        time.sleep(0.5)
        return 0

    monkeypatch.setattr(memory_sweep_worker, "_expire_batch", slow_batch)

    async def go():
        task = memory_sweep_worker.start_memory_sweep_worker()
        assert await asyncio.to_thread(started.wait, 10)
        await memory_sweep_worker.stop_memory_sweep_worker(task)
        return await asyncio.to_thread(MemoryRepository.try_session_lock, engine, SWEEP_LOCK_KEY)

    lock = asyncio.run(go())
    try:
        assert lock is not None
    finally:
        if lock is not None:
            MemoryRepository.release_session_lock(lock, SWEEP_LOCK_KEY)


# ---- 200-row cap ---------------------------------------------------------------------------------

def test_cap_counts_context_rows_but_the_cadence_does_not(world, monkeypatch):  # AC-26
    w = world
    monkeypatch.setattr(mws, "schedule_extraction", lambda conversation_id: None)
    _seed(w.conv, w.m3, ctx=2, complete=199)
    s = SessionLocal()
    try:
        assert MemoryRepository.pending_counts(s, w.conv, [w.m3])[w.m3] == (201, 199)
        mws.record_turn(s, _ctx(w, memories=[_resolved(w, w.m3)]), "x")
        total, complete = MemoryRepository.pending_counts(s, w.conv, [w.m3])[w.m3]
    finally:
        s.close()
    rows = _rows(w, w.m3)
    assert total == 200 == len(rows) and complete == 200  # the 2 context rows counted toward the cap: the cadence did not
    assert _context(w, w.m3) == [] and rows[-1].assistant_text == "x"  # the oldest (context) rows went, the new turn stayed


def test_cap_holds_with_many_context_rows(world, monkeypatch):  # AC-27
    w = world
    monkeypatch.setattr(mws, "schedule_extraction", lambda conversation_id: None)
    s = SessionLocal()
    try:
        for i in range(205):
            s.add(MemoryPendingTurn(conversation_id=w.conv, memory_id=w.m3, external_id=f"{i:064x}", user_text="u",
                                    assistant_text="a", processed_at=_now()))
        s.commit()
        mws.record_turn(s, _ctx(w, memories=[_resolved(w, w.m3)]), "x")
    finally:
        s.close()
    rows = _rows(w, w.m3)
    assert len(rows) == 200 and len(_context(w, w.m3)) == 199 and rows[-1].assistant_text == "x"  # the 6 oldest went
