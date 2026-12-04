"""Unit tests for the collection_id B-tree index of PGVectorStore: _ensure_collection_index and the
once-per-process check that _get_vector_store runs right after the PGVector constructor."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

import tools.vector_stores.pgvector_store as pgvector_store
from tools.vector_stores.pgvector_store import COLLECTION_ID_INDEX, PGVectorStore


class _FakeResult:
    def __init__(self, value):
        self._value = value

    def scalar(self):
        return self._value


class _FakeConnection:
    def __init__(self, results):
        self._results = list(results)
        self.statements = []
        self.execution_options_kw = {}

    def execution_options(self, **kw):
        self.execution_options_kw.update(kw)
        return self

    def execute(self, statement, params=None):
        self.statements.append(str(statement))
        value = self._results.pop(0)
        if isinstance(value, Exception):
            raise value
        return _FakeResult(value)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _FakeEngine:
    def __init__(self, connections):
        self._pending = list(connections)
        self.handed = []

    def connect(self):
        connection = self._pending.pop(0)
        self.handed.append(connection)
        return connection

    def begin(self):
        return self.connect()


def _store(engine):
    store = PGVectorStore.__new__(PGVectorStore)
    store.engine = engine
    return store


class TestEnsureCollectionIndex:
    def test_missing_table_creates_nothing(self):
        """No langchain_pg_embedding table (fresh install, not yet init) -> skip silently."""
        engine = _FakeEngine([_FakeConnection([None])])
        store = _store(engine)

        assert store._ensure_collection_index() is False  # retried on the next PGVector use

        assert not any("CREATE INDEX" in s for c in engine.handed for s in c.statements)

    def test_valid_index_is_a_noop(self):
        """A valid existing index -> nothing is executed."""
        engine = _FakeEngine([_FakeConnection(["table", True])])
        store = _store(engine)

        assert store._ensure_collection_index() is True

        assert not any("CREATE INDEX" in s for c in engine.handed for s in c.statements)

    def test_missing_index_creates_it_concurrently_in_autocommit(self):
        """No index yet -> CREATE INDEX CONCURRENTLY on an AUTOCOMMIT connection."""
        engine = _FakeEngine([
            _FakeConnection(["table", None]),
            _FakeConnection([None]),
        ])
        store = _store(engine)

        assert store._ensure_collection_index() is True

        creator = engine.handed[1]
        assert any("CREATE INDEX CONCURRENTLY IF NOT EXISTS" in s for s in creator.statements)
        assert creator.execution_options_kw == {"isolation_level": "AUTOCOMMIT"}
        assert "ON langchain_pg_embedding (collection_id)" in " ".join(creator.statements)

    def test_invalid_index_is_left_alone(self):
        """INVALID index (another worker building it, or a failed build) -> no DROP, no CREATE."""
        engine = _FakeEngine([
            _FakeConnection(["table", False]),
            _FakeConnection([None]),
            _FakeConnection([None]),
        ])
        store = _store(engine)

        assert store._ensure_collection_index() is True  # logged once, not retried

        assert len(engine.handed) == 1
        assert not any("DROP INDEX" in s or "CREATE INDEX" in s for c in engine.handed for s in c.statements)

    def test_concurrent_failure_has_no_plain_fallback(self):
        """CREATE INDEX CONCURRENTLY failing -> logged, no second (non-concurrent) attempt."""
        engine = _FakeEngine([
            _FakeConnection(["table", None]),
            _FakeConnection([RuntimeError("concurrent failed")]),
            _FakeConnection([None]),
        ])
        store = _store(engine)

        assert store._ensure_collection_index() is True  # logged once, not retried in this process

        assert len(engine.handed) == 2
        assert all("CONCURRENTLY" in s for s in engine.handed[1].statements)

    def test_total_failure_never_raises(self):
        """A broken engine never raises; the check is retried on the next PGVector use."""
        engine = _FakeEngine([_FakeConnection([RuntimeError("db down")])])
        store = _store(engine)

        assert store._ensure_collection_index() is False

        assert not any("CREATE INDEX" in s for c in engine.handed for s in c.statements)


class TestGetVectorStoreEnsuresIndex:
    """_get_vector_store is the only place that builds PGVector (whose constructor creates the tables)."""

    @pytest.fixture
    def store(self, monkeypatch):
        calls = []

        def fake_pgvector(**kwargs):
            calls.append("pgvector")
            return "vector_store"

        monkeypatch.setattr(pgvector_store, "get_embeddings_model", lambda service: "embeddings")
        monkeypatch.setattr(pgvector_store, "PGVector", fake_pgvector)
        store = PGVectorStore(SimpleNamespace(engine=object()))
        store.calls = calls
        return store

    def _ensure(self, store, *results):
        """Replace _ensure_collection_index with a mock returning ``results`` in order."""
        pending = iter(results)

        def ensure():
            store.calls.append("ensure")
            return next(pending)

        mock = MagicMock(side_effect=ensure)
        store._ensure_collection_index = mock
        return mock

    def test_checked_after_the_constructor_and_only_once(self, store):
        ensure = self._ensure(store, True)

        assert store._get_vector_store("silo_1") == "vector_store"
        store._get_vector_store("silo_2")

        assert ensure.call_count == 1
        assert store.calls == ["pgvector", "ensure", "pgvector"]

    def test_rechecked_until_the_table_exists(self, store):
        ensure = self._ensure(store, False, True)

        for _ in range(3):
            store._get_vector_store("silo_1")

        assert ensure.call_count == 2

    def test_a_running_check_is_not_waited_for(self, store):
        ensure = self._ensure(store, True)

        assert PGVectorStore._collection_index_lock.acquire(blocking=False)
        try:
            assert store._get_vector_store("silo_1") == "vector_store"
        finally:
            PGVectorStore._collection_index_lock.release()

        ensure.assert_not_called()
