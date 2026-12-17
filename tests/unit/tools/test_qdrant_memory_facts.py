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


def test_scroll_page_payload_keys_skip_page_content(store):
    _seed(store, 2)
    docs, _ = store.scroll_page("silo_1", 10, payload_keys=["metadata"])
    assert all(d.page_content == "" and d.metadata["agent_id"] == 3 for d in docs)


def test_scroll_page_tolerates_malformed_payloads(store):
    store.client = MagicMock()
    pt = lambda i, payload: MagicMock(id=i, payload=payload)  # noqa: E731
    store.client.scroll.return_value = ([pt("a", {"page_content": None, "metadata": "x"}),
                                         pt("b", {"page_content": 5, "metadata": [1]}), pt("c", None)], None)
    docs, nxt = store.scroll_page("silo_1", 10, payload_keys=["metadata"])
    assert [(d.id, d.page_content, d.metadata) for d in docs] == [("a", "", {}), ("b", "5", {}), ("c", "", {})]
    assert store.client.scroll.call_args.kwargs["with_payload"] == ["metadata"]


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
        rows, nxt = MemorySiloService.list_facts(db, 4, 7, "QDRANT", 2, "c")
    assert rows == [("x", "t", {"a": 1})] and nxt == "next"
    qs.scroll_page.assert_called_once_with("memory_4", 2, "c", tenant="7")
    db.commit.assert_called_once()
    emb.assert_not_called()


def test_delete_fact_qdrant_takes_no_lock_and_no_embeddings():
    qs = MagicMock()
    qs.delete_ids.return_value = 1
    db = MagicMock()
    with patch("services.memory_silo_service._get_vector_store", return_value=qs), \
            patch("services.memory_silo_service.MemoryRepository") as repo, \
            patch("tools.embeddingTools.get_embeddings_model") as emb:
        assert MemorySiloService.delete_fact(db, 4, 7, "QDRANT", "fid") is True
    repo.lock_silo_shared.assert_not_called()
    qs.delete_ids.assert_called_once_with("memory_4", ["fid"], tenant="7")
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
        assert MemorySiloService.delete_fact(db, 4, 7, "PGVECTOR", "fid") is True
    assert calls == ["timeouts", "lock"]
    repo.lock_silo_shared.assert_called_once_with(db, 7, 2000)


def test_delete_fact_pgvector_silo_gone_and_error_rollback():
    db = MagicMock()
    with patch("services.memory_silo_service.MemoryRepository") as repo:
        repo.silo_exists.return_value = False
        assert MemorySiloService.delete_fact(db, 4, 7, "PGVECTOR", "fid") is False
    with patch("services.memory_silo_service.MemoryRepository") as repo:
        repo.silo_exists.return_value = True
        repo.delete_pgvector_fact.side_effect = RuntimeError("down")
        with pytest.raises(RuntimeError):
            MemorySiloService.delete_fact(db, 4, 7, "PGVECTOR", "fid")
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


# ---- one collection per memory, partitioned by silo_key (tenant) -------------------------------------

def _tenant_docs(store, tenant, n, collection="memory_1"):
    ids = sorted(str(uuid.uuid4()) for _ in range(n))
    store.index_precomputed(collection, [Document(id=i, page_content=f"{tenant} fact", metadata={"agent_id": 3})
                                         for i in ids], [[1.0, 0.1 * k, 0.0] for k in range(n)], tenant=tenant)
    return ids


def test_tenants_share_one_collection_and_never_see_each_other(store):
    a, b = _tenant_docs(store, "10", 3), _tenant_docs(store, "11", 2)
    assert [c.name for c in store.client.get_collections().collections] == ["memory_1"]
    docs, nxt = store.scroll_page("memory_1", 10, tenant="10")
    assert [d.id for d in docs] == a and nxt is None
    assert all(d.metadata == {"agent_id": 3, "silo_key": "10"} for d in docs)  # stamped by the store
    assert {d.id for d in store.search_by_vector("memory_1", [1.0, 0.0, 0.0], 10, tenant="11")} == set(b)
    # another tenant's id is "not found": never read, never deleted
    assert store.get_point("memory_1", a[0], tenant="11") is None
    assert store.get_point("memory_1", a[0], tenant="10").page_content == "10 fact"
    assert store.delete_ids("memory_1", [a[0], b[0]], tenant="11") == 1
    assert [d.id for d in store.scroll_page("memory_1", 10, tenant="10")[0]] == a
    store.delete_tenant("memory_1", "10")
    assert store.scroll_page("memory_1", 10, tenant="10") == ([], None)
    assert [d.id for d in store.scroll_page("memory_1", 10, tenant="11")[0]] == b[1:]


def test_delete_tenant_on_missing_collection_raises_not_found(store):
    from tools.vector_stores.qdrant_store import is_qdrant_not_found
    with pytest.raises(Exception) as err:
        store.delete_tenant("memory_404", "1")
    assert is_qdrant_not_found(err.value)


def test_new_tenant_collection_gets_tenant_index_and_per_tenant_hnsw(store):
    store.client = MagicMock()
    store.index_precomputed("memory_1", [Document(id=str(uuid.uuid4()), page_content="f")], [[1.0]], tenant="3")
    hnsw = store.client.create_collection.call_args.kwargs["hnsw_config"]
    assert (hnsw.m, hnsw.payload_m) == (0, 16)
    idx = store.client.create_payload_index.call_args.kwargs
    assert idx["field_name"] == "metadata.silo_key" and idx["field_schema"].is_tenant is True
    # existing collection (409): no index call; an index failure never fails the write
    store.client.reset_mock()
    store.client.create_collection.side_effect = RuntimeError("Collection already exists")
    store.index_precomputed("memory_1", [Document(id=str(uuid.uuid4()), page_content="f")], [[1.0]], tenant="3")
    store.client.create_payload_index.assert_not_called()
    store.client.create_collection.side_effect = None
    store.client.create_payload_index.side_effect = RuntimeError("index down")
    store.index_precomputed("memory_2", [Document(id=str(uuid.uuid4()), page_content="f")], [[1.0]], tenant="3")
    assert store.client.upsert.call_count == 2
    # without a tenant (RAG / legacy): default HNSW, no index, metadata untouched
    store.client.reset_mock()
    store.index_precomputed("silo_1", [Document(id="x", page_content="f", metadata={"a": 1})], [[1.0]])
    assert store.client.create_collection.call_args.kwargs["hnsw_config"] is None
    store.client.create_payload_index.assert_not_called()
    assert store.client.upsert.call_args.kwargs["points"][0].payload["metadata"] == {"a": 1}


def _retriever_kwargs(silo, search_params):
    from services.silo_service import SiloService
    vs = MagicMock()
    with patch("services.silo_service.SessionLocal"), patch.object(SiloService, "get_silo", return_value=silo), \
            patch("services.silo_service._ensure_embedding_active"), \
            patch("services.silo_service._get_vector_store", return_value=vs):
        SiloService.get_silo_retriever(12, search_params)
    return vs.get_retriever.call_args.args


def test_recall_retriever_targets_the_memory_collection_with_a_tenant_filter():
    qsilo = MagicMock(memory_id=4, vector_db_type="QDRANT")
    name, _emb, kwargs = _retriever_kwargs(qsilo, {"k": 3})
    assert name == "memory_4" and kwargs == {"k": 3, "filter": {"silo_key": "12"}}
    # a caller-supplied silo_key can never widen the filter to another tenant
    assert _retriever_kwargs(qsilo, {"k": 3, "silo_key": "99"})[2]["filter"] == {"silo_key": "12"}
    # PGVector memory silos and RAG silos keep their own collection, unfiltered
    assert _retriever_kwargs(MagicMock(memory_id=4, vector_db_type="PGVECTOR"), {"k": 3})[0::2] == (
        "silo_12", {"k": 3})
    assert _retriever_kwargs(MagicMock(memory_id=None, vector_db_type="QDRANT"), {"k": 3})[0::2] == (
        "silo_12", {"k": 3})


def test_update_fact_qdrant_keeps_score_and_recall_count():  # DT-14
    meta = {"agent_id": 1, "score": 5, "recall_count": 2}
    qs = MagicMock()
    qs.get_point.return_value = Document(id="fid", page_content="old", metadata=dict(meta))
    silo = MagicMock(silo_id=7, memory_id=4, vector_db_type="QDRANT")
    db = MagicMock()
    with patch("services.memory_silo_service._get_vector_store", return_value=qs), \
            patch("services.memory_silo_service.MemoryRepository") as repo, \
            patch("services.memory_silo_service.get_embeddings_model") as emb, \
            patch("services.memory_silo_service.set_local_timeouts"), \
            patch.object(MemorySiloService, "get_fact", return_value=("fid", "old", dict(meta))):
        emb.return_value.embed_query.return_value = [0.1]
        repo.silo_exists.return_value = True
        assert MemorySiloService.update_fact(db, silo, "fid", "new") is True
    doc = qs.index_precomputed.call_args.args[1][0]
    assert doc.page_content == "new" and doc.metadata == meta
