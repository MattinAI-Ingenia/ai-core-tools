"""Qdrant fact listing/deleting (AC-56): ``QdrantStore.scroll_page`` / ``delete_ids`` and the silo-service wiring."""
import uuid
from unittest.mock import MagicMock, patch

import pytest
from langchain_core.documents import Document
from qdrant_client import QdrantClient

from services.memory_silo_service import MemorySiloService
from tools.vector_stores.qdrant_store import QdrantStore


@pytest.fixture
def store():
    s = QdrantStore.__new__(QdrantStore)
    s.client = QdrantClient(location=":memory:")
    return s


def _seed(store, n=5, collection="silo_1"):
    ids = sorted(str(uuid.uuid4()) for _ in range(n))
    docs = [Document(id=i, page_content=f"fact {i}", metadata={"agent_id": 3, "created_at": "2026-01-01T00:00:00"})
            for i in ids]
    store.index_precomputed(collection, docs, [[0.1 * (k + 1), 0.5, 0.2] for k in range(n)])
    return ids


def test_scroll_page_paginates_without_repeats(store):
    ids = _seed(store)
    seen, cursor = [], None
    while True:
        docs, cursor = store.scroll_page("silo_1", 2, cursor)
        seen += [d.id for d in docs]
        assert all(d.page_content.startswith("fact ") and d.metadata["agent_id"] == 3 for d in docs)
        if cursor is None:
            break
    assert seen == ids


def test_delete_ids_counts_existing_then_zero(store):
    ids = _seed(store, 2)
    assert store.delete_ids("silo_1", [ids[0]]) == 1
    assert store.delete_ids("silo_1", [ids[0]]) == 0
    docs, nxt = store.scroll_page("silo_1", 10)
    assert [d.id for d in docs] == [ids[1]] and nxt is None


def test_missing_collection_is_empty(store):
    assert store.scroll_page("silo_404", 5) == ([], None)
    assert store.delete_ids("silo_404", [str(uuid.uuid4())]) == 0


def test_other_errors_propagate(store):
    store.client = MagicMock()
    store.client.scroll.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        store.scroll_page("silo_1", 5)


def test_list_facts_qdrant_never_builds_embeddings():
    qs = MagicMock()
    qs.scroll_page.return_value = ([Document(id="x", page_content="t", metadata={"a": 1})], "next")
    db = MagicMock()
    with patch("services.memory_silo_service._get_vector_store", return_value=qs), \
            patch("tools.embeddingTools.get_embeddings_model") as emb:
        rows, nxt = MemorySiloService.list_facts(db, 7, "QDRANT", 2, "c")
    assert rows == [("x", "t", {"a": 1})] and nxt == "next"
    qs.scroll_page.assert_called_once_with("silo_7", 2, "c")
    db.commit.assert_called_once()
    emb.assert_not_called()


def test_delete_fact_qdrant_takes_no_lock_and_no_embeddings():
    qs = MagicMock()
    qs.delete_ids.return_value = 1
    db = MagicMock()
    with patch("services.memory_silo_service._get_vector_store", return_value=qs), \
            patch("services.memory_silo_service.MemoryRepository") as repo, \
            patch("tools.embeddingTools.get_embeddings_model") as emb:
        assert MemorySiloService.delete_fact(db, 7, "QDRANT", "fid") is True
    repo.lock_silo_shared.assert_not_called()
    qs.delete_ids.assert_called_once_with("silo_7", ["fid"])
    db.commit.assert_called()
    emb.assert_not_called()


def test_delete_fact_pgvector_locks_with_bounded_timeouts():
    calls = []
    db = MagicMock()
    with patch("services.memory_silo_service.set_local_timeouts", side_effect=lambda *a: calls.append("timeouts")), \
            patch("services.memory_silo_service.MemoryRepository") as repo:
        repo.lock_silo_shared.side_effect = lambda *a, **k: calls.append("lock")
        repo.silo_exists.return_value = True
        repo.delete_pgvector_fact.return_value = 1
        assert MemorySiloService.delete_fact(db, 7, "PGVECTOR", "fid") is True
    assert calls == ["timeouts", "lock"]
    repo.lock_silo_shared.assert_called_once_with(db, 7, 2000)


def test_delete_fact_pgvector_silo_gone_and_error_rollback():
    db = MagicMock()
    with patch("services.memory_silo_service.MemoryRepository") as repo:
        repo.silo_exists.return_value = False
        assert MemorySiloService.delete_fact(db, 7, "PGVECTOR", "fid") is False
    with patch("services.memory_silo_service.MemoryRepository") as repo:
        repo.silo_exists.return_value = True
        repo.delete_pgvector_fact.side_effect = RuntimeError("down")
        with pytest.raises(RuntimeError):
            MemorySiloService.delete_fact(db, 7, "PGVECTOR", "fid")
    db.rollback.assert_called()


# ---- search_by_vector (memory-quality AC-12, Qdrant) --------------------------------------------

def test_search_by_vector_returns_nearest_in_order(store):
    ids = [str(uuid.uuid4()) for _ in range(5)]
    vecs = [[1.0, 0.0, 0.0], [0.9, 0.1, 0.0], [0.5, 0.5, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    docs = [Document(id=i, page_content=f"fact {n}", metadata={"agent_id": 3}) for n, i in enumerate(ids)]
    store.index_precomputed("silo_1", docs, vecs)
    got = store.search_by_vector("silo_1", [1.0, 0.2, 0.0], 3)
    assert [d.id for d in got] == [ids[1], ids[0], ids[2]]
    assert [d.page_content for d in got] == ["fact 1", "fact 0", "fact 2"]
    assert all(d.metadata == {"agent_id": 3} for d in got)


def test_search_by_vector_missing_collection_is_empty(store):
    assert store.search_by_vector("silo_404", [1.0, 0.0, 0.0], 5) == []


def test_search_by_vector_timeout_and_error_propagation(store):
    store.client = MagicMock()
    store.client.query_points.return_value = MagicMock(points=[])
    assert store.search_by_vector("silo_1", [1.0], 5) == []
    assert store.client.query_points.call_args.kwargs["timeout"] == 10
    store.client.query_points.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        store.search_by_vector("silo_1", [1.0], 5)
