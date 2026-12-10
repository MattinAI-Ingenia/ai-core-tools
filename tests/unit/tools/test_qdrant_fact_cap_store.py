"""Qdrant store helpers of the memory fact cap: ``count_tenant`` / ``touch_ids``."""
import uuid
from unittest.mock import MagicMock

import pytest
from langchain_core.documents import Document
from qdrant_client import QdrantClient

from tools.vector_stores.qdrant_store import QdrantStore


@pytest.fixture
def store():
    s = QdrantStore.__new__(QdrantStore)
    s.client = QdrantClient(location=":memory:")
    return s


def _seed(store, tenant, n):
    ids = [str(uuid.uuid4()) for _ in range(n)]
    docs = [Document(id=i, page_content=f"fact {i}", metadata={"memory_id": 1, "created_at": "2026-01-01"})
            for i in ids]
    store.index_precomputed("memory_1", docs, [[0.1 * (k + 1), 0.5, 0.2] for k in range(n)], tenant=tenant)
    return ids


def test_count_tenant(store):
    mine, theirs = _seed(store, "7", 3), _seed(store, "8", 2)
    assert store.count_tenant("memory_1", "7") == 3
    assert store.count_tenant("memory_1", "7", mine[:2] + [theirs[0], str(uuid.uuid4())]) == 2
    assert store.count_tenant("memory_1", "7", []) == 0
    assert store.count_tenant("memory_404", "7") == 0


def test_touch_ids_merges_metadata_and_respects_tenant(store):
    mine, theirs = _seed(store, "7", 2), _seed(store, "8", 1)
    ghost = str(uuid.uuid4())
    before = store.get_point("memory_1", mine[0])
    other_before = store.get_point("memory_1", theirs[0])
    assert store.touch_ids("memory_1", [mine[0], theirs[0], ghost], "2027-01-01", "7") == 1
    after = store.get_point("memory_1", mine[0])
    assert after.metadata == {**before.metadata, "last_seen_at": "2027-01-01"}
    assert after.metadata["silo_key"] == "7" and after.page_content == before.page_content
    assert store.get_point("memory_1", theirs[0]).metadata == other_before.metadata
    assert store.touch_ids("memory_1", [ghost], "2027-01-01", "7") == 0
    assert store.client.count("memory_1").count == 3
    assert store.touch_ids("memory_404", [ghost], "2027-01-01", "7") == 0


def test_touch_ids_client_calls():
    s = QdrantStore.__new__(QdrantStore)
    s.client = MagicMock()
    s.client.retrieve.return_value = []
    assert s.touch_ids("c", ["x"], "t", "7") == 0
    s.client.set_payload.assert_not_called()
    s.client.upsert.assert_not_called()
    p = MagicMock(id="x", payload={"metadata": {"silo_key": "7"}})
    s.client.retrieve.return_value = [p]
    assert s.touch_ids("c", ["x"], "t", "7") == 1
    kw = s.client.set_payload.call_args.kwargs
    assert kw["key"] == "metadata"
    assert {type(c).__name__ for c in kw["points"].must} == {"HasIdCondition", "FieldCondition"}
    s.client.retrieve.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        s.touch_ids("c", ["x"], "t", "7")
