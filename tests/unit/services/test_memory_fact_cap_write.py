"""Unit tests of the fact cap in the memory write service (plan + write), with an in-memory fake store (no DB)."""
import json
import logging
import time
from contextlib import contextmanager
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import pytest
from langchain_core.documents import Document
from sqlalchemy.exc import OperationalError

from services import memory_write_service as mws
from tools.memory import fact_cap
from utils.service_lifecycle import SERVICE_KIND_AI, ServiceRetiredError

_KEY = mws.SiloKey("o", None, None)
_T0 = datetime(2026, 1, 1)
_SILO = 7
_MEMORY_ID = 3


class _LLM:
    """B/C replies by prompt; records calls and whether each call ran inside the tracing context."""

    def __init__(self, merge=None, forget=None, error=None, tracing=None):
        self.calls, self.inside = [], []
        self.merge, self.forget, self.error, self.tracing = merge, forget, error, tracing

    def invoke(self, msgs):
        self.calls.append(msgs)
        if self.tracing is not None:
            self.inside.append(self.tracing.active)
        if self.error is not None:
            raise self.error
        out = self.merge if msgs[0].content == fact_cap.MERGE_PROMPT else self.forget
        return SimpleNamespace(content=out)


def _merge_out(*texts):
    return json.dumps({"facts": list(texts)})


def _forget_out(*ids):
    return json.dumps({"forget": list(ids)})


def _old(n, start=0):
    return [f"old{i:04d}" for i in range(start, start + n)]


def _extracted(n):
    return [f"Extracted fact {chr(97 + i)} about travel" for i in range(n)]


class _Harness:
    pass


@pytest.fixture
def h(monkeypatch):
    monkeypatch.setattr(mws.logger, "propagate", True)
    h = _Harness()
    h.facts = {}  # id -> (text, metadata)
    repo = mws.MemoryRepository

    def count(db, silo_id, ids=None):
        return len(h.facts) if ids is None else sum(i in h.facts for i in ids)

    def by_age(db, silo_id, limit=None):
        return fact_cap.oldest_first(
            [(i, t, fact_cap.fact_age(m)) for i, (t, m) in h.facts.items()])[:limit]

    def lock(db, silo_id, ids):
        return {i: h.facts[i][0] for i in ids if i in h.facts}

    def texts(db, silo_id, ids):
        return lock(db, silo_id, ids)

    def touch(db, silo_id, ids, seen_at):
        n = 0
        for i in ids:
            if i in h.facts:
                h.facts[i][1]["last_seen_at"] = seen_at
                n += 1
        return n

    def delete(db, silo_id, ids):
        return sum(h.facts.pop(i, None) is not None for i in ids)

    h.repo = {name: MagicMock(side_effect=fn) for name, fn in {
        "count_pgvector_facts": count, "list_pgvector_facts_by_age": by_age, "lock_pgvector_facts": lock, "get_pgvector_texts": texts,
        "touch_pgvector_facts": touch, "delete_pgvector_facts": delete,
        "lock_existing_pending": lambda db, ids: list(ids),
        "get_conversation_exclusion": lambda db, cid: False,
        "get_link_access": lambda db, agent_id, memory_id: (None, "read_write"),
        "lock_silo_shared": lambda db, silo_id, t: None, "lock_silo_cap": lambda db, silo_id, t, shared=False: None,
        "silo_exists": lambda db, silo_id: True, "retire_processed": lambda *a, **k: None}.items()}
    for name, mock in h.repo.items():
        monkeypatch.setattr(repo, name, mock)

    def index(collection, docs, vectors, embedding_service=None, tenant=None):
        for d in docs:
            h.facts[d.id] = (d.page_content, dict(d.metadata))

    def scroll(collection, limit, offset=None, tenant=None):
        return [Document(id=i, page_content=t, metadata=m) for i, (t, m) in h.facts.items()], None

    def count_tenant(collection, tenant, ids=None):
        return count(None, None, ids)

    store = MagicMock()
    store.index_precomputed.side_effect = index
    store.scroll_page.side_effect = scroll
    store.count_tenant.side_effect = count_tenant
    store.get_tenant_texts.side_effect = lambda collection, tenant, ids: lock(None, None, ids)
    store.touch_ids.side_effect = lambda collection, ids, seen_at, tenant=None: touch(None, None, ids, seen_at)
    store.delete_ids.side_effect = lambda collection, ids, tenant=None: delete(None, None, ids)
    h.store = store
    monkeypatch.setattr(mws, "_get_vector_store", lambda vector_db_type=None: store)
    silo = SimpleNamespace(silo_id=_SILO)
    monkeypatch.setattr(mws.MemorySiloService, "get_or_create_silo", lambda db, memory, key: silo)
    monkeypatch.setattr(mws.MemorySiloService, "get_silo_for_key", lambda db, memory_id, app_id, key: silo)

    h.db = MagicMock()
    h.db.begin_nested.return_value.__exit__.return_value = False  # never swallow an exception
    h.embeddings = SimpleNamespace(embed_documents=MagicMock(side_effect=lambda texts: [[0.5]] * len(texts)))

    def seed(n, start=0):
        for i in range(start, start + n):
            h.facts[f"old{i:04d}"] = (f"Old fact number {i}", {"created_at": (_T0 + timedelta(hours=i)).isoformat()})

    h.seed = seed
    return h


def _memory(max_facts, strategy, vdb="PGVECTOR"):
    return SimpleNamespace(memory_id=_MEMORY_ID, app_id=2, scope="open", description="d", embedding_service_id=1,
                           vector_db_type=vdb, context_turns=2, max_facts=max_facts, cap_strategy=strategy)


def _plan(h, llm, memory, facts, key=_KEY, delete_ids=(), touch_ids=(), billing=None):
    return mws._plan_cap(h.db, llm, memory, key, facts, list(delete_ids), list(touch_ids), h.embeddings, billing)


def _write(h, memory, facts, cap, key=_KEY, touch_ids=()):
    return mws._write_group(h.db, memory, key, [1], facts, [[1.0]] * len(facts), [], memory.vector_db_type, "emb",
                            9, 2, 5, touch_ids=touch_ids, cap=cap)


def _deleted(h):
    return [i for c in h.repo["delete_pgvector_facts"].call_args_list for i in c.args[2]]


def _no_leak(caplog, *secrets):
    for rec in caplog.records:
        text = rec.getMessage()
        for s in secrets:
            assert s not in text


# ---- AC-15: no cap, no cost ----

def test_no_cap_touches_nothing_and_grows(h):  # AC-15
    h.seed(500)
    out = _write(h, _memory(None, "oldest"), _extracted(3), None)
    assert out.outcome == "written" and (out.evicted, out.merged, out.fallback) == (0, 0, 0)
    assert len(h.facts) == 503
    for name in ("count_pgvector_facts", "list_pgvector_facts_by_age", "delete_pgvector_facts"):
        h.repo[name].assert_not_called()
    h.repo["lock_silo_cap"].assert_called_once_with(h.db, _SILO, mws._SILO_LOCK_TIMEOUT_MS, shared=True)


def _extract_memory_env(monkeypatch, max_facts, llm, plan, written):
    monkeypatch.setattr(mws, "_short_tx", lambda db: None)
    repo = mws.MemoryRepository
    row = SimpleNamespace(id=1, silo_user_id=None, external_id=None, billing_user_id=None, user_text="u",
                          assistant_text="a", create_date=None)
    for name, value in {"count_complete_pending": 1, "try_acquire_lease": object(),
                        "read_complete_batch": [row], "read_context_turns": []}.items():
        monkeypatch.setattr(repo, name, MagicMock(return_value=value))
    monkeypatch.setattr(repo, "release_lease", MagicMock())
    monkeypatch.setattr(repo, "mark_memory_updated", MagicMock())
    monkeypatch.setattr(mws, "is_retired", lambda s: False)
    monkeypatch.setattr(mws, "create_llm_from_service", lambda *a, **k: llm)
    monkeypatch.setattr(mws, "get_embeddings_model",
                        lambda s: SimpleNamespace(embed_documents=lambda texts: [[1.0]] * len(texts)))
    monkeypatch.setattr(mws, "_find_neighbours", lambda *a, **k: (None, [], False))
    monkeypatch.setattr(mws, "_plan_cap", plan)
    monkeypatch.setattr(mws, "_write_group", written)
    db = MagicMock()
    db.get.return_value = SimpleNamespace(app_id=1)
    memory = SimpleNamespace(memory_id=_MEMORY_ID, write_every_n_turns=1, app_id=2, scope="open",
                             extraction_prompt="P", vector_db_type="PGVECTOR", ai_service_id=11,
                             embedding_service_id=1, context_turns=2, max_facts=max_facts, cap_strategy="merge_oldest")
    return db, memory


def test_extract_memory_without_cap_never_plans(monkeypatch):  # AC-15
    plan, written = Mock(), Mock(return_value=mws._Written("written", _SILO))
    db, memory = _extract_memory_env(monkeypatch, None, SimpleNamespace(
        invoke=lambda msgs: SimpleNamespace(content='{"facts": ["Likes green tea"]}')), plan, written)
    mws._extract_memory(db, 1, 2, None, memory)
    plan.assert_not_called()
    written.assert_called_once()
    assert written.call_args.kwargs["cap"] is None


def test_extract_memory_with_cap_uses_the_extraction_llm(monkeypatch, caplog):  # AC-36, AC-42
    monkeypatch.setattr(mws.logger, "propagate", True)
    llm = SimpleNamespace(invoke=lambda msgs: SimpleNamespace(content='{"facts": ["Likes green tea"]}'))
    step = mws.CapStep(50, calls=1)
    plan, written = Mock(return_value=step), Mock(return_value=mws._Written("written", _SILO))
    db, memory = _extract_memory_env(monkeypatch, 50, llm, plan, written)
    with caplog.at_level(logging.INFO):
        mws._extract_memory(db, 1, 2, None, memory)
    plan.assert_called_once()
    assert plan.call_args.args[1] is llm
    assert written.call_args.kwargs["cap"] is step
    assert "cap_calls=1 cap_fallback=0 duration_ms=" in caplog.text


# ---- AC-27: B end to end ----

def test_merge_oldest_plan_and_write(h, caplog):  # AC-27, AC-42
    caplog.set_level(logging.INFO)
    sentinel = "e" * 64
    key = mws.SiloKey("e", None, sentinel)
    h.seed(100)
    merged = [f"Merged summary topic {chr(97 + i)}" for i in range(12)]
    llm = _LLM(merge=_merge_out(*merged))
    extracted = _extracted(5)
    step = _plan(h, llm, _memory(100, "merge_oldest"), extracted, key=key)
    assert len(llm.calls) == 1 and step.calls == 1 and step.fallback == 0
    msgs = llm.calls[0]
    assert msgs[0].content == fact_cap.MERGE_PROMPT
    human = msgs[1].content
    assert sum(1 for line in human.splitlines() if line.startswith("E")) == 30
    assert "Maximum facts: 15." in human
    window = _old(30)
    assert list(step.window_ids) == window and len(step.merged) == 12
    assert step.merged_created_at == h.facts[window[-1]][1]["created_at"]
    out = _write(h, _memory(100, "merge_oldest"), extracted, step, key=key)
    assert (out.outcome, out.evicted, out.merged, out.fallback) == ("written", 30, 12, 0)
    assert len(h.facts) == 87
    assert not set(window) & set(h.facts)
    for t in extracted + merged:
        assert mws._fact_id(_SILO, t) in h.facts
    assert sorted(_deleted(h)) == window and h.repo["delete_pgvector_facts"].call_count == 1
    new_id = mws._fact_id(_SILO, merged[0])
    assert h.facts[new_id][1]["created_at"] == step.merged_created_at
    _no_leak(caplog, sentinel, *extracted, *merged, merged[0], fact_cap.MERGE_PROMPT, "Old fact number")


# ---- AC-31 / AC-35: no call needed ----

def test_merge_with_a_single_candidate_makes_no_call(h):  # AC-31
    h.seed(10)
    llm = _LLM(merge=_merge_out("x"))
    touch = _old(9, 1)
    step = _plan(h, llm, _memory(10, "merge_oldest"), _extracted(1), touch_ids=touch)
    assert llm.calls == [] and (step.calls, step.fallback) == (0, 0) and not step.merged
    out = _write(h, _memory(10, "merge_oldest"), _extracted(1), step, touch_ids=touch)
    assert out.outcome == "written" and out.touched == 9 and len(h.facts) == 10
    assert "old0000" not in h.facts  # the only untouched old fact is the one A evicts


def test_forget_with_k_equal_to_window_forgets_it_all_without_call(h):  # AC-35
    h.seed(10)
    llm = _LLM(forget=_forget_out("E1"))
    touch = _old(8, 2)
    step = _plan(h, llm, _memory(10, "llm_forget"), _extracted(1), touch_ids=touch)
    assert llm.calls == [] and step.calls == 0 and set(step.forget_ids) == {"old0000", "old0001"}
    out = _write(h, _memory(10, "llm_forget"), _extracted(1), step, touch_ids=touch)
    assert out.evicted == 2 and len(h.facts) == 9


# ---- AC-34: C ----

def test_llm_forget_deletes_exactly_what_the_llm_chose(h):  # AC-34
    h.seed(20)
    llm = _LLM(forget=_forget_out("E1", "E3", "E5", "E7", "E9"))
    step = _plan(h, llm, _memory(20, "llm_forget"), _extracted(3))
    assert llm.calls[0][0].content == fact_cap.FORGET_PROMPT and "Facts to forget: 5." in llm.calls[0][1].content
    assert set(step.forget_ids) == {"old0000", "old0002", "old0004", "old0006", "old0008"} and step.calls == 1
    out = _write(h, _memory(20, "llm_forget"), _extracted(3), step)
    assert out.evicted == 5 and out.merged == 0 and len(h.facts) == fact_cap.cap_target(20)
    assert not set(step.forget_ids) & set(h.facts)
    assert all(mws._fact_id(_SILO, t) in h.facts for t in _extracted(3))


def test_llm_forget_short_answer_is_completed_by_the_oldest_rule(h):  # AC-34
    h.seed(20)
    llm = _LLM(forget=_forget_out("E2", "E4", "E6"))  # k is 7: returns fewer
    step = _plan(h, llm, _memory(20, "llm_forget"), _extracted(5))
    assert len(step.forget_ids) == 3 and step.fallback == 0
    out = _write(h, _memory(20, "llm_forget"), _extracted(5), step)
    assert out.evicted == 5 and len(h.facts) == 20  # exactly the cap
    assert {"old0000", "old0001"} <= set(_old(2)) and not {"old0000", "old0001"} & set(h.facts)
    assert all(mws._fact_id(_SILO, t) in h.facts for t in _extracted(5))


# ---- AC-36: same LLM, tracing off, billing ----

@contextmanager
def _tracing_probe(monkeypatch):
    probe = SimpleNamespace(calls=[], active=False)

    @contextmanager
    def ctx(**kw):
        probe.calls.append(kw)
        probe.active = True
        try:
            yield
        finally:
            probe.active = False

    monkeypatch.setattr(mws, "tracing_context", ctx)
    yield probe


@pytest.mark.parametrize("strategy", ["merge_oldest", "llm_forget"])
def test_cap_call_runs_with_tracing_disabled(h, monkeypatch, strategy):  # AC-36
    h.seed(20)
    with _tracing_probe(monkeypatch) as probe:
        llm = _LLM(merge=_merge_out("Merged a", "Merged b"), forget=_forget_out("E1", "E2", "E3", "E4", "E5"),
                   tracing=probe)
        _plan(h, llm, _memory(20, strategy), _extracted(3))
    assert probe.calls == [{"enabled": False}] and llm.inside == [True]


@pytest.mark.parametrize("billing,fails", [(5, False), (5, True), (None, False), (None, True)])
def test_cap_call_is_billed_once_even_when_it_fails(h, billing, fails):  # AC-36
    h.seed(20)
    llm = _LLM(merge=_merge_out("Merged a", "Merged b"), error=TimeoutError("x") if fails else None)
    with patch.object(mws, "_record_usage") as rec:
        step = _plan(h, llm, _memory(20, "merge_oldest"), _extracted(3), billing=billing)
    assert len(llm.calls) == 1 and step.fallback == int(fails)
    if billing:
        rec.assert_called_once_with(h.db, 5)
    else:
        rec.assert_not_called()


# ---- AC-37: any failure falls back to A ----

def _err(name, status, msg="SECRET"):
    return type(name, (Exception,), {"status_code": status})(msg)


_MODES = ["timeout", "unavailable_503", "connection", "rejected_400", "not_json", "empty_facts", "retired", "snapshot"]


@pytest.mark.parametrize("strategy,mode", [(s, m) for s in ("merge_oldest", "llm_forget") for m in _MODES]
                         + [("merge_oldest", "embed")])
def test_cap_failures_fall_back_to_the_oldest_rule(h, caplog, strategy, mode):  # AC-37, AC-42
    caplog.set_level(logging.INFO)
    sentinel = "f" * 64
    key = mws.SiloKey("e", None, sentinel)
    h.seed(20)
    errors = {"timeout": TimeoutError("SECRET"), "unavailable_503": _err("Unavailable", 503),
              "connection": ConnectionError("SECRET"), "rejected_400": _err("Rejected", 400),
              "retired": ServiceRetiredError(SimpleNamespace(service_id=1, name="SECRET", end_of_service_at=datetime(2026, 1, 1)), SERVICE_KIND_AI)}
    names = {"timeout": "TimeoutError", "unavailable_503": "Unavailable", "connection": "ConnectionError",
             "rejected_400": "Rejected", "retired": "ServiceRetiredError", "snapshot": "OperationalError",
             "embed": "RuntimeError"}
    bad = "not json" if mode == "not_json" else '{"facts": []}'
    llm = _LLM(merge=bad if mode in ("not_json", "empty_facts") else _merge_out("Merged a", "Merged b"),
               forget=bad if mode in ("not_json", "empty_facts") else _forget_out("E1", "E2", "E3", "E4", "E5"),
               error=errors.get(mode))
    if mode == "embed":
        h.embeddings.embed_documents.side_effect = RuntimeError("SECRET")
    patches = []
    if mode == "snapshot":
        patches.append(patch.object(mws, "_read_snapshot", side_effect=OperationalError("SELECT SECRET", {}, Exception("SECRET"))))
    for p in patches:
        p.start()
    try:
        step = _plan(h, llm, _memory(20, strategy), _extracted(3), key=key)
    finally:
        for p in patches:
            p.stop()
    assert step.fallback == 1 and not step.merged and not step.forget_ids
    assert step.calls == (0 if mode == "snapshot" else 1) and len(llm.calls) == step.calls
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(w.startswith("memory extraction: fact cap fallback: ") for w in warnings)
    if mode in names:
        assert any(w.endswith(f"fact cap fallback: {names[mode]}") for w in warnings)
    _no_leak(caplog, "SECRET", sentinel, "Extracted fact", "Old fact number", fact_cap.MERGE_PROMPT)
    h.repo["retire_processed"].reset_mock()
    out = _write(h, _memory(20, strategy), _extracted(3), step, key=key)
    assert (out.outcome, out.fallback, out.merged, out.evicted) == ("written", 1, 0, 3)
    assert len(h.facts) == 20
    h.repo["retire_processed"].assert_called_once()


def test_merge_with_a_missing_original_is_dropped_whole(h, caplog):  # AC-37 (DT-2)
    caplog.set_level(logging.INFO)
    h.seed(20)
    llm = _LLM(merge=_merge_out("Merged a", "Merged b"))
    step = _plan(h, llm, _memory(20, "merge_oldest"), _extracted(3))
    assert step.merged and step.fallback == 0
    del h.facts[step.window_ids[0]]  # someone deleted an original between plan and write
    out = _write(h, _memory(20, "merge_oldest"), _extracted(3), step)
    assert (out.outcome, out.fallback, out.merged) == ("written", 1, 0)
    assert mws._fact_id(_SILO, "Merged a") not in h.facts
    assert len(h.facts) == 20 and "originals_missing" in caplog.text


# ---- AC-40: lock order ----

def test_lock_order_shared_then_cap_then_insert(h):  # AC-40
    h.seed(5)
    mgr = Mock()
    mgr.attach_mock(h.repo["lock_silo_shared"], "shared")
    mgr.attach_mock(h.repo["lock_silo_cap"], "cap")
    mgr.attach_mock(h.store.index_precomputed, "index")
    out = _write(h, _memory(100, "oldest"), _extracted(1), mws.CapStep(100))
    assert out.outcome == "written"
    assert [c[0] for c in mgr.method_calls] == ["shared", "cap", "index"]


def test_cap_lock_mode_follows_the_cap_and_duplicates_only_take_none(h):  # AC-40
    h.seed(5)
    _write(h, _memory(None, "oldest"), _extracted(1), None)  # uncapped inserting write: SHARED
    h.repo["lock_silo_cap"].assert_called_once_with(h.db, _SILO, mws._SILO_LOCK_TIMEOUT_MS, shared=True)
    h.repo["lock_silo_cap"].reset_mock()
    _write(h, _memory(100, "oldest"), _extracted(1), mws.CapStep(100))  # capped: EXCLUSIVE
    h.repo["lock_silo_cap"].assert_called_once_with(h.db, _SILO, mws._SILO_LOCK_TIMEOUT_MS, shared=False)
    h.repo["lock_silo_cap"].reset_mock()
    out = _write(h, _memory(10, "oldest"), [], mws.CapStep(10), touch_ids=["old0001"])
    assert out.outcome == "written" and out.touched == 1
    h.repo["lock_silo_cap"].assert_not_called()


def test_merge_with_an_edited_original_is_dropped_and_a_trims(h, caplog):  # DT-2: a manual edit keeps the id
    caplog.set_level(logging.INFO)
    h.seed(20)
    step = _plan(h, _LLM(merge=_merge_out("Merged a", "Merged b")), _memory(20, "merge_oldest"), _extracted(3))
    assert step.merged and step.fallback == 0
    wid = step.window_ids[0]
    h.facts[wid] = ("Edited by a person", h.facts[wid][1])
    out = _write(h, _memory(20, "merge_oldest"), _extracted(3), step)
    assert (out.outcome, out.fallback, out.merged) == ("written", 1, 0)
    assert mws._fact_id(_SILO, "Merged a") not in h.facts and "originals_missing" in caplog.text
    assert len(h.facts) == 20


# ---- AC-41: Qdrant wiring ----

@pytest.mark.parametrize("strategy", ["oldest", "merge_oldest"])
def test_qdrant_calls_use_the_memory_collection_and_the_silo_tenant(h, strategy):  # AC-41
    h.seed(20)
    memory = _memory(20, strategy, vdb="QDRANT")
    llm = _LLM(merge=_merge_out("Merged a", "Merged b", "Merged c", "Merged d"))
    step = _plan(h, llm, memory, _extracted(3), touch_ids=["old0019"])
    if strategy == "oldest":
        h.store.scroll_page.assert_not_called()
        assert step == mws.CapStep(20)
    else:
        assert step.merged and step.fallback == 0
    out = _write(h, memory, _extracted(3), step, touch_ids=["old0019"])
    assert out.outcome == "written" and out.touched == 1 and len(h.facts) <= 20
    s = h.store
    for m in (s.touch_ids, s.delete_ids):
        assert m.called
    for m in (s.scroll_page, s.touch_ids, s.delete_ids, s.index_precomputed):
        assert m.called
        for c in m.call_args_list:
            assert c.args[0] == "memory_3" and c.kwargs["tenant"] == "7"
    if strategy == "merge_oldest":  # DT-2 check goes through get_tenant_texts(ids)
        s.get_tenant_texts.assert_called_once_with("memory_3", "7", list(step.window_ids))
    for name in ("count_pgvector_facts", "list_pgvector_facts_by_age", "touch_pgvector_facts",
                 "delete_pgvector_facts"):
        h.repo[name].assert_not_called()


# ---- AC-14: Qdrant scan ----

def test_facts_by_age_walks_every_page_and_sorts(h):  # AC-14
    def doc(i, **md):
        return Document(id=i, page_content=f"t{i}", metadata=md)

    pages = [([doc("d", created_at="2026-03-01"), doc("a", created_at="2026-01-01")], "o1"),
             ([doc("c", created_at="2026-02-01", last_seen_at="2026-05-01"), doc("z")], "o2"),
             ([doc("b", created_at="2026-02-01")], None)]
    h.store.scroll_page.side_effect = list(pages)
    got = mws._facts_by_age(h.db, _MEMORY_ID, _SILO, "QDRANT")
    assert [f[0] for f in got] == ["z", "a", "b", "d", "c"]
    assert got == fact_cap.oldest_first(got)
    assert [c.args[2] for c in h.store.scroll_page.call_args_list] == [None, "o1", "o2"]
    h.store.scroll_page.side_effect = list(pages)
    assert [f[0] for f in mws._facts_by_age(h.db, _MEMORY_ID, _SILO, "QDRANT", limit=2)] == ["z", "a"]


# ---- AC-12: touch is fail-soft ----

def test_qdrant_touch_failure_is_a_warning_and_the_write_goes_on(h, caplog):  # AC-12
    caplog.set_level(logging.INFO)
    h.seed(3)
    h.store.touch_ids.side_effect = RuntimeError("SECRET")
    out = _write(h, _memory(None, "oldest", vdb="QDRANT"), _extracted(1), None, touch_ids=["old0001"])
    assert out.outcome == "written" and out.touched == 0
    assert "memory extraction: touch failed: RuntimeError" in caplog.text and "SECRET" not in caplog.text
    h.repo["retire_processed"].assert_called_once()
    h.store.index_precomputed.assert_called_once()


# ---- AC-42: log line ----

def test_written_line_carries_the_cap_counters(caplog, monkeypatch):  # AC-42
    monkeypatch.setattr(mws.logger, "propagate", True)
    caplog.set_level(logging.INFO)
    mws._log("written", memory_id=1, evicted=3, merged=0, touched=1, cap_calls=0, cap_fallback=0,
             start=time.monotonic())
    assert "consolidation_skipped=0 evicted=3 merged=0 touched=1 cap_calls=0 cap_fallback=0 duration_ms=" in caplog.text
