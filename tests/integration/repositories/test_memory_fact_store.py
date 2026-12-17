"""Store-level helpers of the memory fact cap on real PostgreSQL (PGVector tables): count, age order, touch, lock."""
import hashlib
import random

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from sqlalchemy import text
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import sessionmaker

from repositories.memory_repository import MemoryRepository as R
from services.silo_service import _get_vector_store

pytestmark = pytest.mark.integration

class DetEmbeddings(Embeddings):
    """Deterministic 8-dimensional vectors (same helper as test_memory_write_service, kept local to stay standalone)."""

    @staticmethod
    def _v(t):
        return [b / 255.0 + 0.01 for b in hashlib.sha256(t.encode()).digest()[:8]]

    def embed_documents(self, texts):
        return [self._v(t) for t in texts]

    def embed_query(self, t):
        return self._v(t)


_CREATED = "2026-01-01T00:00:00"


def _doc(i, **meta):
    return Document(id=i, page_content=f"fact {i}", metadata={"memory_id": 1, **meta})


@pytest.fixture
def store(test_engine, monkeypatch):
    monkeypatch.setattr("tools.vector_stores.pgvector_store.get_embeddings_model", lambda es: DetEmbeddings())
    n = 10**9 + random.randint(0, 10**8)
    vs = _get_vector_store(vector_db_type="PGVECTOR")
    emb = DetEmbeddings()

    def put(silo, docs):
        vs.index_precomputed(f"silo_{silo}", docs, emb.embed_documents([d.page_content for d in docs]),
                             embedding_service=None)

    docs = [
        _doc("b", last_seen_at="2026-03-01T00:00:00", created_at=_CREATED),  # age 2026-03
        _doc("a", created_at="2026-02-01T00:00:00"),                          # age 2026-02
        _doc("c", created_at="2026-02-01T00:00:00"),                          # same age as "a" -> id order
        _doc("none"),                                                         # no age -> first
        _doc("1-z", created_at="2026-04-01T00:00:00"),
        _doc("10a", created_at="2026-04-01T00:00:00"),                        # C collation: "1-z" < "10a"
    ]
    put(n, docs)
    put(n + 1, [_doc("other", created_at=_CREATED)])
    maker = sessionmaker(bind=test_engine)
    yield SimpleNs(silo=n, other=n + 1, maker=maker)
    with test_engine.begin() as c:
        names = [f"silo_{n}", f"silo_{n + 1}"]
        c.execute(text("DELETE FROM langchain_pg_embedding WHERE collection_id IN "
                       "(SELECT uuid FROM langchain_pg_collection WHERE name = ANY(:n))"), {"n": names})
        c.execute(text("DELETE FROM langchain_pg_collection WHERE name = ANY(:n)"), {"n": names})


class SimpleNs:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _row(s, silo, fid):
    return s.execute(text(
        "SELECT cmetadata, document, embedding::text FROM langchain_pg_embedding WHERE id = :i AND collection_id IN "
        "(SELECT uuid FROM langchain_pg_collection WHERE name = :n)"), {"i": fid, "n": f"silo_{silo}"}).first()


def test_order_count_and_limit(store):
    with store.maker() as s:
        got = [r[0] for r in R.list_pgvector_facts_for_eviction(s, store.silo, "oldest")]
        assert got == ["none", "a", "c", "b", "1-z", "10a"]  # written by hand: no age, age asc, id asc (COLLATE C)
        assert [r[0] for r in R.list_pgvector_facts_for_eviction(s, store.silo, "oldest", limit=2)] == ["none", "a"]
        assert R.list_pgvector_facts_for_eviction(s, store.silo + 5000, "oldest") == []
        assert R.count_pgvector_facts(s, store.silo) == 6
        assert R.count_pgvector_facts(s, store.silo + 5000) == 0


def _seed_scored(monkeypatch, rows):
    """Index ``rows`` ((id, metadata) pairs) into a fresh collection; returns the silo id (the fixture cleans up)."""
    monkeypatch.setattr("tools.vector_stores.pgvector_store.get_embeddings_model", lambda es: DetEmbeddings())
    n = 10**9 + random.randint(0, 10**8)
    docs = [Document(id=i, page_content=f"fact {i}", metadata=md) for i, md in rows]
    _get_vector_store(vector_db_type="PGVECTOR").index_precomputed(
        f"silo_{n}", docs, DetEmbeddings().embed_documents([d.page_content for d in docs]), embedding_service=None)
    return n


@pytest.fixture
def scored(test_engine, monkeypatch):
    age = {"created_at": "2026-01-01T00:00:00"}
    rows = [("s1", {**age, "score": 1, "recall_count": 3}),
            ("s2", {**age, "score": 2, "recall_count": 9}),
            ("s5", {**age, "score": 5}),
            ("s4", {"created_at": "2026-02-01T00:00:00", "score": 4, "recall_count": 1}),
            ("absent", {"created_at": "2026-03-01T00:00:00", "recall_count": True}),
            ("bad", {"created_at": "2026-02-01T00:00:00", "score": "x", "recall_count": "x"}),
            ("s7", {"created_at": "2026-01-15T00:00:00", "score": 7, "recall_count": -1}),
            ("tr", {"created_at": "2026-02-01T00:00:00", "score": True, "recall_count": 2}),
            ("fl", {"created_at": "2026-02-01T00:00:00", "score": 4.5, "recall_count": 1.5}),
            ("nul", {"created_at": "2026-02-01T00:00:00", "score": None, "recall_count": None, "last_seen_at": None}),
            ("f5", {"created_at": "2026-02-01T00:00:00", "score": 5.0, "recall_count": 5.0}),
            ("s_str", {"created_at": "2026-02-01T00:00:00", "score": "5", "recall_count": "5"}),
            ("big", {**age, "score": 1, "recall_count": 10**30}),
            ("negz", {"created_at": "2026-02-01T00:00:00", "score": -0, "recall_count": -0}),
            ("sci", {"created_at": "2026-02-01T00:00:00", "score": 1e3, "recall_count": 1e3}),
            ("seen", {**age, "last_seen_at": "2026-06-01T00:00:00", "score": 3, "recall_count": 4})]
    n = _seed_scored(monkeypatch, rows)
    yield SimpleNs(silo=n, maker=sessionmaker(bind=test_engine), rows=rows)
    with test_engine.begin() as c:
        c.execute(text("DELETE FROM langchain_pg_embedding WHERE collection_id IN "
                       "(SELECT uuid FROM langchain_pg_collection WHERE name = :n)"), {"n": f"silo_{n}"})
        c.execute(text("DELETE FROM langchain_pg_collection WHERE name = :n"), {"n": f"silo_{n}"})


def test_eviction_order_with_malformed_values_matches_python(scored):  # AC-15, AC-33
    from tools.memory.fact_cap import eviction_order, fact_from_metadata
    with scored.maker() as s:
        stored = s.execute(text(
            "SELECT id, cmetadata FROM langchain_pg_embedding WHERE collection_id IN "
            "(SELECT uuid FROM langchain_pg_collection WHERE name = :n)"), {"n": f"silo_{scored.silo}"}).all()
        facts = [fact_from_metadata(i, md) for i, md in stored]
        useful = R.list_pgvector_facts_for_eviction(s, scored.silo, "least_useful")
        recalled = R.list_pgvector_facts_for_eviction(s, scored.silo, "least_recalled")
        # written by hand: score asc (malformed, 5.0, "5", 1e3 = 3), then age (seen = 2026-06), then id; big/s1 tie
        assert [r[0] for r in useful] == ["big", "s1", "s2", "s7", "bad", "f5", "fl", "negz", "nul", "s_str", "sci", "tr", "absent", "seen",
                                         "s4", "s5"]
        # score asc, then recalls asc (malformed/float/str = 0; tr 2, seen 4 after; big = 10**30 last of the 1s), age, id
        assert [r[0] for r in recalled] == ["s1", "big", "s2", "s7", "bad", "f5", "fl", "negz", "nul", "s_str", "sci", "absent", "tr",
                                          "seen", "s4", "s5"]
        for got, strategy in ((useful, "least_useful"), (recalled, "least_recalled")):
            assert got == [tuple(f) for f in eviction_order(facts, strategy)]
            assert all(type(r[2]) is int and type(r[3]) is int for r in got)
        by_id = {r[0]: r for r in useful}
        assert (by_id["s7"][2], by_id["s7"][3]) == (3, 0) and (by_id["s2"][2], by_id["s2"][3]) == (2, 9)
        assert (by_id["s4"][2], by_id["s4"][3]) == (4, 1) and (by_id["seen"][2], by_id["seen"][3]) == (3, 4)
        assert [r[0] for r in R.list_pgvector_facts_for_eviction(s, scored.silo, "least_useful", limit=3)] == [
            "big", "s1", "s2"]
        with pytest.raises(ValueError):
            R.list_pgvector_facts_for_eviction(s, scored.silo, "merge_oldest")


def test_touch_keeps_everything_else(store):
    with store.maker() as s:
        before = _row(s, store.silo, "a")
        assert R.touch_pgvector_facts(s, store.silo, ["a", "ghost", "other"], "2027-01-01T00:00:00") == 1
        after = _row(s, store.silo, "a")
        assert after[0] == {**before[0], "last_seen_at": "2027-01-01T00:00:00"}
        assert after[1:] == before[1:]
        assert R.count_pgvector_facts(s, store.silo) == 6
        assert "last_seen_at" not in _row(s, store.other, "other")[0]
        s.execute(text("UPDATE langchain_pg_embedding SET cmetadata = NULL WHERE id = 'none' AND collection_id IN "
                       "(SELECT uuid FROM langchain_pg_collection WHERE name = :n)"), {"n": f"silo_{store.silo}"})
        assert R.touch_pgvector_facts(s, store.silo, ["none"], "2027-01-02T00:00:00") == 1
        assert _row(s, store.silo, "none")[0] == {"last_seen_at": "2027-01-02T00:00:00"}
        s.rollback()


def test_add_pgvector_recalls(store, scored):  # AC-38 / AC-39 (repository level)
    with scored.maker() as s:
        before = {i: _row(s, scored.silo, i) for i in ("s1", "s5", "bad", "absent", "s4")}
        assert R.add_pgvector_recalls(s, scored.silo, ["s1", "s5", "bad", "absent", "ghost", "other"]) == 4
        got = {i: _row(s, scored.silo, i)[0] for i in before}
        assert [got[i]["recall_count"] for i in ("s1", "s5", "bad", "absent")] == [4, 1, 1, 1]
        for i in ("s1", "s5", "bad", "absent"):  # the other keys stay
            assert {k: v for k, v in got[i].items() if k != "recall_count"} == \
                {k: v for k, v in before[i][0].items() if k != "recall_count"}
        assert got["s4"] == before["s4"][0]
        assert R.add_pgvector_recalls(s, scored.silo, ["s1"]) == 1
        assert _row(s, scored.silo, "s1")[0]["recall_count"] == 5
        assert R.add_pgvector_recalls(s, scored.silo, []) == 0
        assert R.add_pgvector_recalls(s, scored.silo + 5000, ["s1"]) == 0
        s.rollback()
    with store.maker() as s:
        other_before = _row(s, store.other, "other")
        s.execute(text("UPDATE langchain_pg_embedding SET cmetadata = NULL WHERE id = 'none' AND collection_id IN "
                       "(SELECT uuid FROM langchain_pg_collection WHERE name = :n)"), {"n": f"silo_{store.silo}"})
        assert R.add_pgvector_recalls(s, store.silo, ["none", "other"]) == 1  # "other" is in another collection
        assert _row(s, store.silo, "none")[0] == {"recall_count": 1}
        assert _row(s, store.other, "other") == other_before
        s.execute(text("UPDATE langchain_pg_embedding SET cmetadata = '\"str\"'::jsonb WHERE id = 'b' AND collection_id "
                       "IN (SELECT uuid FROM langchain_pg_collection WHERE name = :n)"), {"n": f"silo_{store.silo}"})
        assert R.add_pgvector_recalls(s, store.silo, ["b", "c"]) == 1  # non-object metadata: skipped, no failure
        assert R.delete_pgvector_facts(s, store.silo, ["a"]) == 1
        assert R.add_pgvector_recalls(s, store.silo, ["a"]) == 0  # deleted meanwhile: nothing, no error
        s.rollback()


def test_delete(store):
    with store.maker() as s:
        assert R.delete_pgvector_facts(s, store.silo, ["a", "ghost", "other"]) == 1
        assert R.count_pgvector_facts(s, store.silo) == 5
        assert R.count_pgvector_facts(s, store.other) == 1
        s.rollback()


def test_cap_lock_exclusive_and_independent_of_shared(store):
    s1, s2 = store.maker(), store.maker()
    try:
        R.lock_silo_cap(s1, store.silo, 200)
        with pytest.raises(OperationalError):
            R.lock_silo_cap(s2, store.silo, 200)
        s2.rollback()
        s1.rollback()
        R.lock_silo_shared(s1, store.silo, 200)
        R.lock_silo_cap(s2, store.silo, 200)  # different key spaces
    finally:
        s1.rollback(); s2.rollback(); s1.close(); s2.close()


def test_cap_lock_shared_holders_coexist_and_block_the_exclusive_one(store):
    s1, s2, s3 = store.maker(), store.maker(), store.maker()
    try:
        R.lock_silo_cap(s1, store.silo, 200, shared=True)
        R.lock_silo_cap(s2, store.silo, 200, shared=True)  # two shared holders do not block each other
        with pytest.raises(OperationalError):
            R.lock_silo_cap(s3, store.silo, 200)  # exclusive waits for the shared ones
        s3.rollback(); s1.rollback(); s2.rollback()
        R.lock_silo_cap(s1, store.silo, 200)
        with pytest.raises(OperationalError):
            R.lock_silo_cap(s2, store.silo, 200, shared=True)  # and a shared one waits for the exclusive
    finally:
        for s in (s1, s2, s3):
            s.rollback(); s.close()

