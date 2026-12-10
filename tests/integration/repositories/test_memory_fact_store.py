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
        got = [r[0] for r in R.list_pgvector_facts_by_age(s, store.silo)]
        assert got == ["none", "a", "c", "b", "1-z", "10a"]  # written by hand: no age, age asc, id asc (COLLATE C)
        assert [r[0] for r in R.list_pgvector_facts_by_age(s, store.silo, limit=2)] == ["none", "a"]
        assert R.list_pgvector_facts_by_age(s, store.silo + 5000) == []
        assert R.count_pgvector_facts(s, store.silo) == 6
        assert R.count_pgvector_facts(s, store.silo, ["a", "b", "ghost", "other"]) == 2
        assert R.count_pgvector_facts(s, store.silo, []) == 0
        assert R.count_pgvector_facts(s, store.silo + 5000) == 0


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


def test_delete(store):
    with store.maker() as s:
        assert R.delete_pgvector_facts(s, store.silo, ["a", "ghost", "other"]) == 1
        assert R.count_pgvector_facts(s, store.silo) == 5
        assert R.count_pgvector_facts(s, store.other) == 1
        s.rollback()


def test_row_lock_blocks_delete(store):
    s1, s2 = store.maker(), store.maker()
    try:
        assert R.lock_pgvector_facts(s1, store.silo, ["a", "ghost"]) == {"a": "fact a"}
        s2.execute(text("SET LOCAL lock_timeout = '200ms'"))
        with pytest.raises(OperationalError):
            R.delete_pgvector_facts(s2, store.silo, ["a"])
    finally:
        s1.rollback(); s2.rollback(); s1.close(); s2.close()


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


def test_get_pgvector_texts(store):
    with store.maker() as s:
        assert R.get_pgvector_texts(s, store.silo, ["a", "ghost", "other"]) == {"a": "fact a"}
        assert R.get_pgvector_texts(s, store.silo, []) == {}
        s.rollback()
