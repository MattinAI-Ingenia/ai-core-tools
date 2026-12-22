"""Unit tests of the fact cap in the memory write service (write path), with an in-memory fake store (no DB)."""
import logging
import re
import time
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
from langchain_core.documents import Document

from services import memory_write_service as mws
from tools.memory import fact_cap
from tools.memory.consolidation import CONSOLIDATION_PROMPT

_KEY = mws.SiloKey("o", None, None)
_T0 = datetime(2026, 1, 1)
_SILO = 7
_MEMORY_ID = 3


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

    def count(db, silo_id):
        return len(h.facts)

    def for_eviction(db, silo_id, strategy, limit=None):
        return [tuple(f) for f in fact_cap.eviction_order(
            [fact_cap.fact_from_metadata(i, m) for i, (t, m) in h.facts.items()], strategy)][:limit]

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
        "count_pgvector_facts": count, "list_pgvector_facts_for_eviction": for_eviction,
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

    def scroll(collection, limit, offset=None, tenant=None, payload_keys=None):
        return [Document(id=i, page_content=t, metadata=m) for i, (t, m) in h.facts.items()], None

    def count_tenant(collection, tenant):
        return count(None, None)

    store = MagicMock()
    store.index_precomputed.side_effect = index
    store.scroll_page.side_effect = scroll
    store.count_tenant.side_effect = count_tenant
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
    return SimpleNamespace(memory_id=_MEMORY_ID, app_id=2, scope="open", name="n", description="d", embedding_service_id=1,
                           vector_db_type=vdb, context_turns=2, max_facts=max_facts, cap_strategy=strategy)


def _write(h, memory, facts, cap, key=_KEY, touch_ids=(), scores=None):
    scores = [3] * len(facts) if scores is None else scores
    return mws._write_group(h.db, memory, key, [1], facts, [[1.0]] * len(facts), [], memory.vector_db_type, "emb",
                            9, 2, 5, touch_ids=touch_ids, cap=cap, scores=scores)


# ---- AC-15: no cap, no cost ----

@pytest.mark.parametrize("strategy", ["oldest", "least_useful", "least_recalled"])
def test_no_cap_touches_nothing_and_grows(h, strategy):  # AC-15, AC-20
    h.seed(500)
    out = _write(h, _memory(None, strategy), _extracted(3), None)
    assert out.outcome == "written" and out.evicted == 0
    assert len(h.facts) == 503
    for name in ("count_pgvector_facts", "list_pgvector_facts_for_eviction", "delete_pgvector_facts"):
        h.repo[name].assert_not_called()
    h.repo["lock_silo_cap"].assert_called_once_with(h.db, _SILO, mws._SILO_LOCK_TIMEOUT_MS, shared=True)


def _extract_memory_env(monkeypatch, max_facts, llm, written):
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
    monkeypatch.setattr(mws, "_write_group", written)
    db = MagicMock()
    db.get.return_value = SimpleNamespace(app_id=1)
    memory = SimpleNamespace(memory_id=_MEMORY_ID, write_every_n_turns=1, app_id=2, scope="open",
                             extraction_prompt="P", vector_db_type="PGVECTOR", ai_service_id=11,
                             name="n", description="d", embedding_service_id=1, context_turns=2, max_facts=max_facts, cap_strategy="oldest")
    return db, memory


def test_extract_memory_without_cap_passes_no_cap(monkeypatch):  # AC-15
    written = Mock(return_value=mws._Written("written", _SILO))
    db, memory = _extract_memory_env(monkeypatch, None, SimpleNamespace(
        invoke=lambda msgs: SimpleNamespace(content='{"facts": ["Likes green tea"]}')), written)
    mws._extract_memory(db, 1, 2, None, memory)
    written.assert_called_once()
    assert written.call_args.kwargs["cap"] is None


def test_extract_memory_with_cap_passes_max_facts(monkeypatch, caplog):  # AC-42
    monkeypatch.setattr(mws.logger, "propagate", True)
    llm = SimpleNamespace(invoke=lambda msgs: SimpleNamespace(content='{"facts": ["Likes green tea"]}'))
    written = Mock(return_value=mws._Written("written", _SILO))
    db, memory = _extract_memory_env(monkeypatch, 50, llm, written)
    with caplog.at_level(logging.INFO):
        mws._extract_memory(db, 1, 2, None, memory)
    assert written.call_args.kwargs["cap"] == 50
    assert "evicted=" in caplog.text and "touched=" in caplog.text


# ---- AC-40: lock order ----

def test_lock_order_shared_then_cap_then_insert(h):  # AC-40
    h.seed(5)
    mgr = Mock()
    mgr.attach_mock(h.repo["lock_silo_shared"], "shared")
    mgr.attach_mock(h.repo["lock_silo_cap"], "cap")
    mgr.attach_mock(h.store.index_precomputed, "index")
    out = _write(h, _memory(100, "oldest"), _extracted(1), 100)
    assert out.outcome == "written"
    assert [c[0] for c in mgr.method_calls] == ["shared", "cap", "index"]


def test_cap_lock_mode_follows_the_cap_and_duplicates_only_take_none(h):  # AC-40
    h.seed(5)
    _write(h, _memory(None, "oldest"), _extracted(1), None)  # uncapped inserting write: SHARED
    h.repo["lock_silo_cap"].assert_called_once_with(h.db, _SILO, mws._SILO_LOCK_TIMEOUT_MS, shared=True)
    h.repo["lock_silo_cap"].reset_mock()
    _write(h, _memory(100, "oldest"), _extracted(1), 100)  # capped: EXCLUSIVE
    h.repo["lock_silo_cap"].assert_called_once_with(h.db, _SILO, mws._SILO_LOCK_TIMEOUT_MS, shared=False)
    h.repo["lock_silo_cap"].reset_mock()
    out = _write(h, _memory(10, "oldest"), [], 10, touch_ids=["old0001"])
    assert out.outcome == "written" and out.touched == 1
    h.repo["lock_silo_cap"].assert_not_called()


# ---- AC-41: Qdrant wiring ----

def test_qdrant_calls_use_the_memory_collection_and_the_silo_tenant(h):  # AC-41
    h.seed(20)
    memory = _memory(20, "oldest", vdb="QDRANT")
    out = _write(h, memory, _extracted(3), 20, touch_ids=["old0019"])
    assert out.outcome == "written" and out.touched == 1 and len(h.facts) <= 20
    s = h.store
    for m in (s.scroll_page, s.touch_ids, s.delete_ids, s.index_precomputed):
        assert m.called
        for c in m.call_args_list:
            assert c.args[0] == "memory_3" and c.kwargs["tenant"] == "7"
    assert s.count_tenant.called
    for c in s.count_tenant.call_args_list:
        assert tuple(c.args) == ("memory_3", "7")  # a wrong/None tenant would count the whole memory collection
    for name in ("count_pgvector_facts", "list_pgvector_facts_for_eviction", "touch_pgvector_facts",
                 "delete_pgvector_facts"):
        h.repo[name].assert_not_called()


# ---- AC-21: Qdrant wiring per strategy ----

@pytest.mark.parametrize("strategy,base,override,victim", [
    ("oldest", {}, {}, "old0000"),
    ("least_useful", {"score": 4}, {"old0005": {"score": 1}}, "old0005"),
    ("least_recalled", {"score": 3, "recall_count": 5}, {"old0007": {"recall_count": 0}}, "old0007"),
])
def test_qdrant_eviction_per_strategy_uses_tenant_and_deletes_the_expected_id(h, strategy, base, override, victim):
    h.seed(20)
    for i, (_, md) in h.facts.items():
        md.update(base, **override.get(i, {}))
    seeded = set(h.facts)
    out = _write(h, _memory(20, strategy, vdb="QDRANT"), _extracted(1), 20)
    assert out.outcome == "written" and out.evicted == 1 and len(h.facts) == 20
    s = h.store
    assert victim not in h.facts and seeded - set(h.facts) == {victim}
    assert [c.args[1] for c in s.delete_ids.call_args_list] == [[victim]]
    for m in (s.scroll_page, s.delete_ids, s.index_precomputed):
        for c in m.call_args_list:
            assert c.args[0] == "memory_3" and c.kwargs["tenant"] == "7"
    assert all(c.kwargs["payload_keys"] == ["metadata"] for c in s.scroll_page.call_args_list)
    for c in s.count_tenant.call_args_list:
        assert tuple(c.args) == ("memory_3", "7")
    for name in ("count_pgvector_facts", "list_pgvector_facts_for_eviction", "delete_pgvector_facts"):
        h.repo[name].assert_not_called()


# ---- AC-15: Qdrant scan ----

def test_facts_for_eviction_walks_every_page_and_matches_the_pure_order(h):
    def doc(i, **md):
        return Document(id=i, page_content=f"t{i}", metadata=md)

    docs = [[doc("d", created_at="2026-03-01", score=5), doc("a", created_at="2026-01-01", score="x")],
            [doc("c", created_at="2026-02-01", last_seen_at="2026-05-01", score=1), doc("z", score=True)],
            [doc("b", created_at="2026-02-01", score=7, recall_count=-1)]]
    pages = [(docs[0], "o1"), (docs[1], "o2"), (docs[2], None)]
    h.store.scroll_page.side_effect = list(pages)
    got = mws._facts_for_eviction(h.db, _MEMORY_ID, _SILO, "QDRANT", "least_useful")
    assert [f.id for f in got] == ["c", "z", "a", "b", "d"]  # written by hand: score 1, then the 3s by age, then 5
    every = [fact_cap.fact_from_metadata(d.id, d.metadata) for page in docs for d in page]
    assert got == fact_cap.eviction_order(every, "least_useful")
    assert [c.args[2] for c in h.store.scroll_page.call_args_list] == [None, "o1", "o2"]
    h.store.scroll_page.side_effect = list(pages)
    assert [f.id for f in mws._facts_for_eviction(h.db, _MEMORY_ID, _SILO, "QDRANT", "least_useful", limit=2)] == [
        "c", "z"]


# ---- AC-19 / AC-35: strategies on the write path ----

def _ids_of(texts):
    return {t: mws._fact_id(_SILO, t) for t in texts}


def test_least_useful_keeps_the_highest_scores_new_facts_compete(h):  # AC-19
    texts = _extracted(15)
    scores = [1, 2, 3, 4, 5] * 3
    out = _write(h, _memory(10, "least_useful"), texts, 10, scores=scores)
    assert out.outcome == "written" and out.evicted == 5 and len(h.facts) == 10
    ids = _ids_of(texts)
    twos = sorted(ids[t] for t, sc in zip(texts, scores) if sc == 2)
    expected = {ids[t] for t, sc in zip(texts, scores) if sc >= 3} | {twos[-1]}  # ties: same created_at -> id
    assert set(h.facts) == expected
    assert set(h.facts) != {ids[t] for t in texts[:10]}  # not the first ten extracted


def test_least_useful_new_low_facts_are_evicted_before_old_high_ones(h):  # AC-19
    for i in range(10):
        h.facts[f"hi{i}"] = (f"High {i}", {"created_at": "2026-01-01", "score": 5, "recall_count": 0})
    out = _write(h, _memory(10, "least_useful"), _extracted(12), 10)
    assert out.evicted == 12 and set(h.facts) == {f"hi{i}" for i in range(10)}


def test_least_recalled_protects_the_inserts_and_keeps_the_best_scored(h):  # AC-35
    h.seed(4)
    texts = _extracted(15)
    scores = [1, 2, 3, 4, 5] * 3
    out = _write(h, _memory(10, "least_recalled"), texts, 10, scores=scores)
    assert out.evicted == 9 and len(h.facts) == 10
    ids = _ids_of(texts)
    keep = [1, 2, 3, 4, 7, 8, 9, 12, 13, 14]  # 5s, 4s, 3s and the first 2 extracted (stable ties)
    assert set(h.facts) == {ids[texts[i]] for i in keep}


def test_unknown_strategy_is_normalised_to_oldest_with_one_warning(caplog, monkeypatch):
    monkeypatch.setattr(mws.logger, "propagate", True)
    caplog.set_level(logging.WARNING)
    assert mws._known_strategy("merge_oldest") == "oldest"
    assert [r.getMessage() for r in caplog.records] == [
        "memory extraction: unknown cap_strategy 'merge_oldest', using oldest"]
    caplog.clear()
    assert [mws._known_strategy(x) for x in fact_cap.CAP_STRATEGIES] == list(fact_cap.CAP_STRATEGIES)
    assert not caplog.records


def test_small_insert_batch_least_recalled_evicts_old_least_useful_evicts_the_new(h):
    for strategy, gone in (("least_recalled", "old"), ("least_useful", "new")):
        h.facts.clear()
        for i in range(10):
            h.facts[f"hi{i}"] = (f"High {i}", {"created_at": "2026-01-01", "score": 5, "recall_count": 0})
        texts = _extracted(3)
        out = _write(h, _memory(10, strategy), texts, 10, scores=[1, 1, 1])
        new = set(_ids_of(texts).values())
        assert out.evicted == 3 and len(h.facts) == 10
        assert out.kept == (3 if gone == "old" else 0)  # 0 = no "Memory updated" stamp for this write
        if gone == "old":  # inserts protected (|P| <= cap): 3 old facts go
            assert new <= set(h.facts) and len([i for i in h.facts if i.startswith("hi")]) == 7
        else:  # no protection: the 3 low-score inserts go
            assert not new & set(h.facts) and len([i for i in h.facts if i.startswith("hi")]) == 10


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
    mws._log("written", memory_id=1, evicted=3, touched=1, start=time.monotonic())
    line = caplog.records[-1].getMessage()
    assert re.findall(r"\b(\w+)=", line) == [
        "reason", "trigger", "memory_id", "silo_id", "conversation_id", "turns", "facts", "facts_dropped",
        "duplicates", "replaced", "consolidations", "consolidation_invalid", "consolidation_skipped", "evicted",
        "touched", "unscored", "duration_ms"]


# ---- AC-11 / AC-12: score metadata ----

def test_qdrant_write_carries_score_and_zero_recall_count(h):  # AC-11
    out = _write(h, _memory(None, "oldest", vdb="QDRANT"), _extracted(2), None, scores=[5, 2])
    assert out.outcome == "written"
    docs = h.store.index_precomputed.call_args.args[1]
    assert [d.metadata["score"] for d in docs] == [5, 2] and [d.metadata["recall_count"] for d in docs] == [0, 0]


def test_fact_documents_share_one_created_at_and_default_to_three():
    docs = mws._fact_documents(7, _extracted(3), 1, 2, 3)
    assert {d.metadata["created_at"] for d in docs} == {docs[0].metadata["created_at"]}
    assert [d.metadata["score"] for d in docs] == [3, 3, 3]
    assert all(d.metadata["recall_count"] == 0 for d in docs)


def test_duplicate_keeps_values_replace_deletes_and_new_facts_get_scores(h, monkeypatch):  # AC-12
    h.facts["E1"] = ("Existing one", {"created_at": "2026-01-01", "score": 2, "recall_count": 7})
    h.facts["E2"] = ("Existing two", {"created_at": "2026-01-01", "recall_count": 9})
    monkeypatch.setattr(mws.MemoryRepository, "delete_pgvector_fact",
                        lambda db, silo_id, i: int(h.facts.pop(i, None) is not None))
    answers = {"extract": '{"facts":[{"text":"N1","score":4},{"text":"N2","score":5},{"text":"N3","score":1}]}',
               "consolidate": '{"decisions": [{"new": "N1", "action": "duplicate", "existing": ["E1"]},'
                              ' {"new": "N2", "action": "replace", "existing": ["E2"]},'
                              ' {"new": "N3", "action": "add", "existing": []}]}'}

    def invoke(msgs):
        key = "consolidate" if msgs[0].content == CONSOLIDATION_PROMPT else "extract"
        return SimpleNamespace(content=answers[key])

    db, memory = _extract_memory_env(monkeypatch, None, SimpleNamespace(invoke=invoke), mws._write_group)
    monkeypatch.setattr(mws, "_find_neighbours", lambda *a, **k: (
        _SILO, [("E1", "Existing one", "2026-01-01"), ("E2", "Existing two", "2026-01-01")], False))
    mws._extract_memory(db, 1, 2, None, memory)
    inserted = {d.page_content: d.metadata for d in h.store.index_precomputed.call_args.args[1]}
    assert sorted(inserted) == ["N2", "N3"]
    assert (inserted["N2"]["score"], inserted["N2"]["recall_count"]) == (5, 0)
    assert (inserted["N3"]["score"], inserted["N3"]["recall_count"]) == (1, 0)
    assert "E2" not in h.facts
    e1 = h.facts["E1"][1]
    assert e1["score"] == 2 and e1["recall_count"] == 7 and "last_seen_at" in e1
