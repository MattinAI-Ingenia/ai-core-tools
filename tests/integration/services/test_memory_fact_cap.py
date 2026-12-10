"""Integration tests of the per-silo fact cap on a real PGVector (step_005 smoke; step_007 extends this file)."""
import json
import logging
import re
import threading
from datetime import datetime

import pytest
from langchain_core.documents import Document
from sqlalchemy import func, select, text

from db.database import SessionLocal
from models.conversation import Conversation
from models.embedding_service import EmbeddingService
from models.memory import Memory
from repositories.memory_repository import MEMORY_CAP_LOCK_NS, MemoryRepository
from services import memory_write_service as mws
from services.memory_silo_service import MemorySiloService, SiloKey
from services.silo_service import _get_vector_store
from tests.integration.services.test_memory_write_service import (  # noqa: F401  (fixtures + helpers)
    SENTINEL, DetEmbeddings, _add, _context, _decisions, _docs, _memory_updated_at, _propagate_logs,
    _set_access, _silos, _unprocessed, _update, _written, pg_fakes, world,
)
from tools.memory.consolidation import CONSOLIDATION_PROMPT
from tools.memory.fact_cap import FORGET_PROMPT, MERGE_PROMPT

pytestmark = pytest.mark.integration

OPEN = SiloKey("o", None, None)


def test_oldest_cap_keeps_exactly_the_cap(world, pg_fakes, caplog):  # AC-18
    w = world
    _update(Memory, Memory.memory_id, w.m3, max_facts=10)
    old = [f"Old fact number {i}" for i in range(10)]
    s = SessionLocal()
    try:
        silo = MemorySiloService.get_or_create_silo(s, s.get(Memory, w.m3), SiloKey("o", None, None))
        s.commit()
        silo_id = silo.silo_id
        _get_vector_store(vector_db_type="PGVECTOR").index_precomputed(
            f"silo_{silo_id}",
            [Document(id=mws._fact_id(silo_id, t), page_content=t,
                      metadata={"memory_id": w.m3, "created_at": "2026-01-%02dT00:00:00" % (i + 1)})
             for i, t in enumerate(old)],
            DetEmbeddings().embed_documents(old), embedding_service=s.get(EmbeddingService, w.emb))
    finally:
        s.close()
    new = ["New fact A", "New fact B", "New fact C"]
    adds = lambda msgs: json.dumps({"decisions": [  # noqa: E731
        {"new": f"N{n}", "action": "add", "existing": []}
        for n in re.findall(r"^N(\d+):", msgs[1].content, re.M)]})
    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = new, adds
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert _docs(w) == sorted(old[3:] + new) and len(_docs(w)) == 10
    assert "evicted=3" in _written(caplog)


# ---- step_007 ----------------------------------------------------------------------------------------------------

@pytest.fixture
def capfx(pg_fakes):
    """``capfx.cap`` (str, callable or Exception) answers the B (MERGE_PROMPT) / C (FORGET_PROMPT) call."""
    cap = type("Cap", (), {"cap": None, "calls": []})()
    orig = pg_fakes.llm.answer

    def route(msgs):
        if msgs[0].content in (MERGE_PROMPT, FORGET_PROMPT):
            cap.calls.append(msgs[0].content)
            out = cap.cap(msgs) if callable(cap.cap) else cap.cap
            assert out is not None, "unexpected B/C call"
            return out
        return orig(msgs)

    pg_fakes.llm.answer = route
    cap.pg = pg_fakes
    return cap


def _seed(w, memory_id, key, items):
    """Create the silo of ``key`` and write ``(text, extra metadata)`` items; returns the silo id."""
    s = SessionLocal()
    try:
        silo = MemorySiloService.get_or_create_silo(s, s.get(Memory, memory_id), key)
        s.commit()
        silo_id = silo.silo_id
        texts = [t for t, _ in items]
        _get_vector_store(vector_db_type="PGVECTOR").index_precomputed(
            f"silo_{silo_id}",
            [Document(id=mws._fact_id(silo_id, t), page_content=t, metadata={"memory_id": memory_id, **md})
             for t, md in items],
            DetEmbeddings().embed_documents(texts), embedding_service=s.get(EmbeddingService, w.emb))
    finally:
        s.close()
    return silo_id


def _aged(texts):
    return [(t, {"created_at": "2026-01-%02dT00:00:00" % (i + 1)}) for i, t in enumerate(texts)]


def _facts(silo_id):
    s = SessionLocal()
    try:
        return s.execute(text(
            "SELECT e.id, e.document, e.cmetadata FROM langchain_pg_embedding e JOIN langchain_pg_collection c "
            "ON c.uuid = e.collection_id WHERE c.name = :n ORDER BY e.document"), {"n": f"silo_{silo_id}"}).all()
    finally:
        s.close()


def _texts(silo_id):
    return sorted(r[1] for r in _facts(silo_id))


def _embedding_text(silo_id, fact):
    s = SessionLocal()
    try:
        return s.execute(text("SELECT e.embedding::text FROM langchain_pg_embedding e WHERE e.id = :i"),
                         {"i": mws._fact_id(silo_id, fact)}).scalar()
    finally:
        s.close()


def _all_add(msgs):
    return json.dumps({"decisions": [{"new": f"N{n}", "action": "add", "existing": []}
                                     for n in re.findall(r"^N(\d+):", msgs[1].content, re.M)]})


def _eidx(msgs, txt):
    m = re.search(r"^(E\d+)(?: \([0-9-]+\))?: " + re.escape(txt) + "$", msgs[1].content, re.M)
    assert m, msgs[1].content
    return m.group(1)


def _dup_of(txt):
    """Consolidation: ``duplicate`` for the new fact whose text is ``txt`` (naming its E<i>), ``add`` for the rest."""
    def answer(msgs):
        out = []
        for n, t in re.findall(r"^N(\d+): (.*)$", msgs[1].content, re.M):
            out.append({"new": f"N{n}", "action": "duplicate", "existing": [_eidx(msgs, txt)]} if t == txt
                       else {"new": f"N{n}", "action": "add", "existing": []})
        return json.dumps({"decisions": out})
    return answer


def _fields(line):
    return {k: int(v) for k, v in re.findall(r"\b(evicted|merged|touched|cap_calls|cap_fallback)=(\d+)", line)}


def _run(conv, timeout=60):
    """Run one extraction in a thread: a cross-connection hang (AD-6) fails the test instead of blocking the run."""
    t = threading.Thread(target=mws._extract_conversation, args=(conv,), daemon=True)
    t.start()
    t.join(timeout)
    assert not t.is_alive(), "extraction hung (cross-connection lock?)"


def _old(n=10):
    return [f"Old fact number {i}" for i in range(n)]


def test_touch_only_duplicate(world, pg_fakes, caplog):  # AC-10
    w = world
    start = datetime.utcnow().isoformat()
    sid = _seed(w, w.m3, OPEN, _aged(_old(3)))
    before = {r[1]: r for r in _facts(sid)}
    emb_before = _embedding_text(sid, _old()[1])
    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = [_old()[1]], _dup_of(_old()[1])
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    after = {r[1]: r for r in _facts(sid)}
    assert sorted(after) == sorted(before)
    assert after[_old()[1]][2]["last_seen_at"] >= start
    assert after[_old()[1]][2]["created_at"] == before[_old()[1]][2]["created_at"]
    for t in (_old()[0], _old()[2]):
        assert "last_seen_at" not in after[t][2]
    assert _embedding_text(sid, _old()[1]) == emb_before
    assert _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2
    assert _memory_updated_at(w)[0] is None
    assert _fields(_written(caplog))["touched"] == 1


def test_touch_of_a_fact_deleted_meanwhile_creates_nothing(world, pg_fakes, caplog):  # AC-11
    w = world
    sid = _seed(w, w.m3, OPEN, _aged(["Gone fact"]))

    def delete_then_dup(msgs):
        s = SessionLocal()
        try:
            MemoryRepository.delete_pgvector_fact(s, sid, mws._fact_id(sid, "Gone fact"))
            s.commit()
        finally:
            s.close()
        return _dup_of("Gone fact")(msgs)

    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = ["Gone fact"], delete_then_dup
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert _facts(sid) == [] and _unprocessed(w, w.m3) == []
    assert _fields(_written(caplog))["touched"] == 0


def test_failing_touch_keeps_the_insert(world, pg_fakes, monkeypatch, caplog):  # AC-12 (PG)
    w = world
    sid = _seed(w, w.m3, OPEN, _aged(["Known fact"]))
    monkeypatch.setattr(MemoryRepository, "touch_pgvector_facts",
                        staticmethod(lambda db, *a: db.execute(text("SELECT 1/0"))))
    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = ["Known fact", "Brand new fact"], _dup_of("Known fact")
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert "touch failed: DataError" in caplog.text and "division by zero" not in caplog.text
    assert _texts(sid) == ["Brand new fact", "Known fact"]
    assert _unprocessed(w, w.m3) == [] and "reason=written" in caplog.text


def test_duplicates_only_after_losing_write_does_not_touch(world, pg_fakes, caplog):  # AC-13 (a)
    w = world
    sid = _seed(w, w.m3, OPEN, _aged(["Known fact"]))

    def flip_then_dup(msgs):
        _set_access(w, w.m3, "read")
        return _dup_of("Known fact")(msgs)

    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = ["Known fact"], flip_then_dup
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    (row,) = _facts(sid)
    assert "last_seen_at" not in row[2] and _unprocessed(w, w.m3) == [] and "reason=written" in caplog.text


def test_duplicates_only_after_silo_purge_creates_no_silo(world, pg_fakes, test_engine, caplog):  # AC-13 (b)
    w = world
    sid = _seed(w, w.m3, OPEN, _aged(["Known fact"]))

    def purge_then_dup(msgs):
        with test_engine.begin() as c:
            c.execute(text("DELETE FROM langchain_pg_embedding WHERE collection_id IN "
                           "(SELECT uuid FROM langchain_pg_collection WHERE name = :n)"), {"n": f"silo_{sid}"})
            c.execute(text("DELETE FROM langchain_pg_collection WHERE name = :n"), {"n": f"silo_{sid}"})
            c.execute(text('DELETE FROM "Silo" WHERE silo_id = :i'), {"i": sid})
        return _dup_of("Known fact")(msgs)

    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = ["Known fact"], purge_then_dup
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert _silos(w) == 0 and _unprocessed(w, w.m3) == []


def test_over_cap_silo_with_only_duplicates_touches_without_cap_lock(world, pg_fakes, monkeypatch, caplog):  # AC-16
    w = world
    sid = _seed(w, w.m3, OPEN, _aged([f"Fact {i:02d}" for i in range(15)]))
    _update(Memory, Memory.memory_id, w.m3, max_facts=10)
    calls = []
    real = MemoryRepository.lock_silo_cap
    monkeypatch.setattr(MemoryRepository, "lock_silo_cap",
                        staticmethod(lambda *a, **k: calls.append(1) or real(*a, **k)))
    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = ["Fact 03"], _dup_of("Fact 03")
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    f = _fields(_written(caplog))
    assert f["touched"] == 1 and f["evicted"] == 0 and len(_facts(sid)) == 15 and calls == []


def test_cap_applies_per_user_key_only_on_write(world, pg_fakes, caplog):  # AC-17
    w = world
    _update(Memory, Memory.memory_id, w.m2, max_facts=100)
    own = _seed(w, w.m2, SiloKey("u", w.owner, None), _aged([f"Owner fact {i:02d}" for i in range(50)]))
    other = _seed(w, w.m2, SiloKey("u", w.stranger, None), _aged([f"Stranger fact {i:02d}" for i in range(50)]))
    _update(Memory, Memory.memory_id, w.m2, max_facts=10)
    assert (len(_facts(own)), len(_facts(other))) == (50, 50)
    _add(w, w.m2, 2, user=w.owner)
    pg_fakes.facts, pg_fakes.consolidation = ["Owner newest fact"], _all_add
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert len(_facts(own)) == 10 and "Owner newest fact" in _texts(own) and len(_facts(other)) == 50


def test_inserts_alone_over_the_cap_keep_the_first_extracted(world, pg_fakes, monkeypatch):  # AC-19
    w = world
    monkeypatch.setenv("AICT_MEMORY_MAX_FACTS_PER_EXTRACTION", "15")
    _update(Memory, Memory.memory_id, w.m3, max_facts=10)
    sid = _seed(w, w.m3, OPEN, _aged(_old(4)))
    new = [f"Extracted fact {i:02d}" for i in range(15)]
    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = new, _all_add
    mws._extract_conversation(w.conv)
    assert _texts(sid) == sorted(new[:10])


def test_touched_fact_is_not_evicted_while_older_ones_exist(world, pg_fakes, caplog):  # AC-21
    w = world
    _update(Memory, Memory.memory_id, w.m3, max_facts=10)
    sid = _seed(w, w.m3, OPEN, _aged(_old()))
    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = [_old()[0], "Brand new fact"], _dup_of(_old()[0])
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert _texts(sid) == sorted([_old()[0], *_old()[2:], "Brand new fact"])
    f = _fields(_written(caplog))
    assert (f["touched"], f["evicted"]) == (1, 1)


def test_cap_counts_per_external_key(world, pg_fakes):  # AC-22
    w = world
    _update(Memory, Memory.memory_id, w.m3, max_facts=10)
    a = _seed(w, w.m3, SiloKey("e", None, "a" * 64), _aged([f"A fact {i}" for i in range(10)]))
    b = _seed(w, w.m3, SiloKey("e", None, "b" * 64), _aged([f"B fact {i}" for i in range(10)]))
    _add(w, w.m3, 3, ext="a" * 64)
    pg_fakes.facts, pg_fakes.consolidation = ["A new one", "A new two"], _all_add
    mws._extract_conversation(w.conv)
    assert len(_facts(a)) == 10 and "A new one" in _texts(a) and len(_facts(b)) == 10
    assert _texts(b) == sorted(f"B fact {i}" for i in range(10))


def test_merge_within_projected_cap_makes_no_call(world, capfx, caplog):  # AC-24
    w = world
    _update(Memory, Memory.memory_id, w.m3, max_facts=10, cap_strategy="merge_oldest")
    sid = _seed(w, w.m3, OPEN, _aged(_old(5)))
    _add(w, w.m3, 3)
    capfx.pg.facts, capfx.pg.consolidation = ["New A", "New B", "New C"], _all_add
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    f = _fields(_written(caplog))
    assert capfx.calls == [] and (f["cap_calls"], f["evicted"]) == (0, 0) and len(_facts(sid)) == 8


def _merge_setup(w, capfx):
    _update(Memory, Memory.memory_id, w.m3, max_facts=10, cap_strategy="merge_oldest")
    sid = _seed(w, w.m3, OPEN, _aged(_old()))
    _add(w, w.m3, 3)
    capfx.pg.facts, capfx.pg.consolidation = ["New A", "New B", "New C"], _all_add
    return sid


def test_merge_end_to_end(world, capfx, caplog):  # AC-28, AC-29, AC-42
    w = world
    start = datetime.utcnow().isoformat()
    sid = _merge_setup(w, capfx)
    seen = {}

    def merged(msgs):
        seen["human"] = msgs[1].content
        return json.dumps({"facts": [_old()[5], "New A", "Merged fact X"]})

    capfx.cap = merged
    with caplog.at_level(logging.INFO):
        _run(w.conv)  # AC-28 canary: the identical original is rewritten while LangChain's session is open
    rows = {r[1]: r for r in _facts(sid)}
    assert "Maximum facts: 6" in seen["human"]
    assert sorted(rows) == sorted([_old()[5], "New A", "New B", "New C", "Merged fact X"])
    assert rows[_old()[5]][0] == mws._fact_id(sid, _old()[5])
    assert rows[_old()[5]][2]["created_at"] == "2026-01-10T00:00:00"  # newest age of W
    assert rows["New A"][2]["created_at"] >= start  # AC-29: once, with the extraction's date
    assert len([r for r in _facts(sid) if r[1] == "New A"]) == 1
    assert _fields(_written(caplog)) == {"evicted": 9, "merged": 2, "touched": 0, "cap_calls": 1, "cap_fallback": 0}
    assert _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2


def test_merge_with_an_original_gone_falls_back_to_oldest(world, capfx, caplog):  # AC-30
    w = world
    sid = _merge_setup(w, capfx)

    def delete_then_merge(msgs):
        s = SessionLocal()
        try:
            MemoryRepository.delete_pgvector_fact(s, sid, mws._fact_id(sid, _old()[3]))
            s.commit()
        finally:
            s.close()
        return json.dumps({"facts": ["Merged fact X"]})

    capfx.cap = delete_then_merge
    with caplog.at_level(logging.INFO):
        _run(w.conv)
    # 9 left + 3 new = 12 -> A drops the 2 oldest; the deleted text never comes back and nothing merged is inserted
    assert _texts(sid) == sorted([_old()[2], *_old()[4:], "New A", "New B", "New C"])
    f = _fields(_written(caplog))
    assert (f["cap_fallback"], f["evicted"], f["merged"]) == (1, 2, 0)


def test_forget_end_to_end(world, capfx, caplog):  # AC-34
    w = world
    _update(Memory, Memory.memory_id, w.m3, max_facts=10, cap_strategy="llm_forget")
    sid = _seed(w, w.m3, OPEN, _aged(_old()))
    _add(w, w.m3, 3)
    capfx.pg.facts, capfx.pg.consolidation = ["New A", "New B", "New C"], _all_add
    capfx.cap = json.dumps({"forget": ["E1", "E2", "E3", "E4"]})
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert _texts(sid) == sorted([*_old()[4:], "New A", "New B", "New C"]) and len(_facts(sid)) == 9
    f = _fields(_written(caplog))
    assert (f["evicted"], f["merged"], f["cap_calls"], f["cap_fallback"]) == (4, 0, 1, 0)


def test_failing_merge_call_applies_only_oldest(world, capfx, caplog):  # AC-37, AC-42
    w = world
    sid = _merge_setup(w, capfx)
    capfx.cap = TimeoutError("slow")
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert _texts(sid) == sorted([*_old()[3:], "New A", "New B", "New C"]) and len(_facts(sid)) == 10
    assert _fields(_written(caplog)) == {"evicted": 3, "merged": 0, "touched": 0, "cap_calls": 1, "cap_fallback": 1}
    assert _unprocessed(w, w.m3) == [] and len(_context(w, w.m3)) == 2


def test_written_line_has_cap_fields_and_no_content(world, pg_fakes, caplog):  # AC-18 / AC-42
    w = world
    _update(Memory, Memory.memory_id, w.m3, max_facts=10)
    sid = _seed(w, w.m3, OPEN, _aged([f"Old {SENTINEL} {i}" for i in range(10)]))
    _add(w, w.m3, 3, user_text=SENTINEL)
    pg_fakes.facts, pg_fakes.consolidation = [f"New {SENTINEL} {i}" for i in range(3)], _all_add
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert _fields(_written(caplog)) == {"evicted": 3, "merged": 0, "touched": 0, "cap_calls": 0, "cap_fallback": 0}
    assert len(_facts(sid)) == 10 and SENTINEL not in caplog.text


def test_concurrent_capped_writers_leave_exactly_the_cap(world, pg_fakes, caplog):  # AC-38
    w = world
    _update(Memory, Memory.memory_id, w.m3, max_facts=10)
    sid = _seed(w, w.m3, OPEN, _aged(_old()))
    s = SessionLocal()
    try:
        conv2 = Conversation(agent_id=w.agent, user_id=w.owner, session_id=f"conv2_{w.conv}")
        s.add(conv2)
        s.commit()
        w2 = type("W", (), {"conv": conv2.conversation_id})()
    finally:
        s.close()

    def answer(msgs):
        if msgs[0].content == CONSOLIDATION_PROMPT:
            return _all_add(msgs)
        tag = "A" if "uA0" in msgs[1].content else "B"
        return json.dumps({"facts": [f"Fact {tag}{i}" for i in range(3)]})

    pg_fakes.llm.answer, pg_fakes.llm.delay = answer, 0.3
    _add(w, w.m3, 3, user_text="uA")
    _add(w2, w.m3, 3, user_text="uB")
    with caplog.at_level(logging.INFO):
        ts = [threading.Thread(target=mws._extract_conversation, args=(c,), daemon=True) for c in (w.conv, w2.conv)]
        [t.start() for t in ts]
        [t.join(60) for t in ts]
    assert not any(t.is_alive() for t in ts)
    assert len([r for r in caplog.records if "reason=written" in r.getMessage()]) == 2
    assert len(_facts(sid)) == 10


def test_cap_lock_held_elsewhere_fails_the_write_and_keeps_rows(world, pg_fakes, caplog):  # AC-39
    w = world
    _update(Memory, Memory.memory_id, w.m3, max_facts=10)
    sid = _seed(w, w.m3, OPEN, _aged(_old()))
    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = ["New A", "New B", "New C"], _all_add
    s2 = SessionLocal()
    try:
        s2.execute(select(func.pg_advisory_xact_lock(MEMORY_CAP_LOCK_NS, sid)))
        with caplog.at_level(logging.INFO):
            _run(w.conv)
    finally:
        s2.rollback()
        s2.close()
    assert "reason=error" in caplog.text and _texts(sid) == sorted(_old())
    assert len(_unprocessed(w, w.m3)) == 3
