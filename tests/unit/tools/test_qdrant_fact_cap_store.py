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
    _seed(store, "7", 3), _seed(store, "8", 2)
    assert store.count_tenant("memory_1", "7") == 3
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


def test_score_metadata_round_trips_and_an_upsert_overwrites_it():  # AC-11 / AC-14
    from services import memory_write_service as mws  # noqa: PLC0415
    s = QdrantStore.__new__(QdrantStore)
    s.client = QdrantClient(location=":memory:")
    docs = mws._fact_documents(7, ["Ane uses Windows 11"], 1, 2, 3, scores=[5])
    fid = docs[0].id
    s.index_precomputed("memory_1", docs, [[0.1, 0.5, 0.2]], tenant="7")
    md = s.get_point("memory_1", fid).metadata
    assert (md["score"], md["recall_count"], md["silo_key"]) == (5, 0, "7")
    s.touch_ids("memory_1", [fid], "2027-01-01", "7")
    s.client.set_payload("memory_1", payload={"recall_count": 4}, key="metadata", points=[fid])
    assert s.get_point("memory_1", fid).metadata["recall_count"] == 4
    new = mws._fact_documents(7, ["Ane uses Windows 11"], 1, 2, 3, scores=[2])
    assert new[0].id == fid
    s.index_precomputed("memory_1", new, [[0.1, 0.5, 0.2]], tenant="7")
    assert s.get_point("memory_1", fid).metadata == {**new[0].metadata, "silo_key": "7"}


def test_add_recalls_increments_only_own_existing_points(store):  # AC-38 / AC-39
    mine, theirs = _seed(store, "7", 3), _seed(store, "8", 1)
    ghost = str(uuid.uuid4())
    for pid, extra in zip(mine, [{"recall_count": 2}, {"recall_count": "x"}, {}]):
        store.client.set_payload("memory_1", payload={**extra, "score": 4}, key="metadata", points=[pid])
    before = [store.get_point("memory_1", i) for i in mine]
    other_before = store.get_point("memory_1", theirs[0])
    assert store.add_recalls("memory_1", [*mine, theirs[0], ghost], "7") == 3
    after = [store.get_point("memory_1", i) for i in mine]
    assert [a.metadata["recall_count"] for a in after] == [3, 1, 1]
    for b, a in zip(before, after):
        assert {k: v for k, v in a.metadata.items() if k != "recall_count"} == \
            {k: v for k, v in b.metadata.items() if k != "recall_count"}
        assert a.page_content == b.page_content
    assert store.get_point("memory_1", theirs[0]).metadata == other_before.metadata
    assert store.client.count("memory_1").count == 4
    assert store.add_recalls("memory_1", [ghost], "7") == 0
    assert store.add_recalls("memory_404", [ghost], "7") == 0


def test_add_recalls_client_calls():
    s = QdrantStore.__new__(QdrantStore)
    s.client = MagicMock()
    s.client.retrieve.return_value = []
    assert s.add_recalls("c", ["x"], "7") == 0
    s.client.batch_update_points.assert_not_called()
    s.client.retrieve.return_value = [MagicMock(id="x", payload={"metadata": {"silo_key": "7"}}),
                                      MagicMock(id="y", payload={"metadata": {"silo_key": "7", "recall_count": 2}})]
    assert s.add_recalls("c", ["x", "y"], "7") == 2
    s.client.batch_update_points.assert_called_once()
    ops = s.client.batch_update_points.call_args.kwargs["update_operations"]
    assert len(ops) == 2 and all(type(o).__name__ == "SetPayloadOperation" for o in ops)
    assert [o.set_payload.payload for o in ops] == [{"recall_count": 1}, {"recall_count": 3}]
    for o in ops:
        assert o.set_payload.key == "metadata" and o.set_payload.points is None
        assert {type(c).__name__ for c in o.set_payload.filter.must} == {"HasIdCondition", "FieldCondition"}
    s.client.retrieve.side_effect = RuntimeError("boom")
    with pytest.raises(RuntimeError):
        s.add_recalls("c", ["x"], "7")


def test_add_recalls_skips_malformed_metadata():
    s = QdrantStore.__new__(QdrantStore)
    s.client = MagicMock()
    s.client.retrieve.return_value = [MagicMock(id="bad", payload={"metadata": "oops"}),
                                      MagicMock(id="ok", payload={"metadata": {"silo_key": "7"}})]
    assert s.add_recalls("c", ["bad", "ok"], "7") == 1
    ops = s.client.batch_update_points.call_args.kwargs["update_operations"]
    assert len(ops) == 1 and ops[0].set_payload.payload == {"recall_count": 1}
