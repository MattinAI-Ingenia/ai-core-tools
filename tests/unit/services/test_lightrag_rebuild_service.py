"""Unit tests for LightRagRebuildService (vector rebuild with estimate and progress).

All LightRAG / Neo4j / Qdrant / network dependencies are mocked.
"""

import asyncio
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from services import lightrag_rebuild_service as module
from services.lightrag_rebuild_service import LightRagRebuildService
from utils.error_handlers import ConflictError

pytestmark = pytest.mark.asyncio


# ---------------------------------------------------------------------------
# Fakes mirroring the LightRAG 1.5.8 rebuild_vdb source types
# ---------------------------------------------------------------------------

def _fake_rag(labels, nodes, edges, chunk_rows):
    graph = MagicMock()
    graph.iter_labels = MagicMock(return_value=_async_gen([labels]))

    async def get_nodes_batch(names):
        return {n: nodes[n] for n in names if n in nodes}
    graph.get_nodes_batch = get_nodes_batch

    graph.iter_edges = MagicMock(return_value=_async_gen([edges]))

    kv = MagicMock()
    kv.iter_rows = MagicMock(return_value=_async_gen(chunk_rows))

    rag = MagicMock()
    rag.chunk_entity_relation_graph = graph
    rag.entities_vdb = MagicMock()
    rag.relationships_vdb = MagicMock()
    rag.chunks_vdb = MagicMock()
    rag.text_chunks = kv
    rag._build_global_config.return_value = {"fake": True}
    return rag


async def _async_gen(batches):
    for b in batches:
        yield b


def _fake_silo(silo_id=66, vector_db_type="LIGHTRAG"):
    silo = MagicMock()
    silo.silo_id = silo_id
    silo.vector_db_type = vector_db_type
    silo.rebuild_state = None
    silo.last_error = None
    silo.last_error_at = None
    silo.embedding_service = SimpleNamespace(service_id=2, name="bge-m3", description="bge-m3")
    return silo


def _patch_db_session(monkeypatch):
    session = MagicMock()
    monkeypatch.setattr(module, "SessionLocal", MagicMock(return_value=session))
    return session


# ---------------------------------------------------------------------------
# (a) estimate math
# ---------------------------------------------------------------------------

class TestEstimateRebuild:
    def _make_fake_rag(self):
        # 2 valid labels ("A", "B") + 1 skipped blank; descriptions 300+100 chars.
        labels = ["A", "B", "  "]
        nodes = {"A": {"description": "d" * 300}, "B": {"description": "d" * 100}}
        # 1 valid edge + 1 skipped (no source); 2+1+1+40 chars of content.
        edges = [
            {"source": "A", "target": "B", "keywords": "kw", "description": "d" * 40},
            {"source": None, "target": "B", "keywords": "x", "description": "y"},
        ]
        # 1 valid chunk (400 chars) + 1 skipped (no content).
        rows = [{"content": "c" * 400, "chunk_id": "x"}, {"content": "", "chunk_id": "y"}]
        return _fake_rag(labels, nodes, edges, rows)

    def _run_estimate(self, monkeypatch, silo, rag, rate=1000.0, price=0.02):
        store = MagicMock()
        store._get_rag_instance.return_value = rag
        store._run_on_collection_loop.side_effect = lambda c, coro: asyncio.run(coro)
        monkeypatch.setattr(LightRagRebuildService, "_open_store", staticmethod(lambda s: store))
        monkeypatch.setattr(LightRagRebuildService, "_sample_embed_chars_per_second", staticmethod(lambda s: rate))
        monkeypatch.setattr(
            "services.pricing_service.PricingService.get_embedding_pricing",
            staticmethod(lambda db, model: price),
        )
        db = MagicMock()
        with patch("services.lightrag_rebuild_service.ensure_lightrag_services_reachable"):
            return LightRagRebuildService.estimate_rebuild(db, silo)

    def test_counts_tokens_seconds_and_cost(self, monkeypatch):
        estimate = self._run_estimate(monkeypatch, _fake_silo(), self._make_fake_rag())

        # chars: entities 1+300 + 1+100; relationship 2+1+1+40; chunk 400 → 846
        assert estimate["entities"] == 2
        assert estimate["relationships"] == 1
        assert estimate["chunks"] == 1
        assert estimate["estimated_tokens"] == 846 // 4
        assert estimate["estimated_seconds"] == max(1, round(846 / 1000))
        assert estimate["estimated_cost_usd"] == pytest.approx((846 // 4) * 0.02 / 1_000_000)

    def test_no_cost_when_the_model_is_unknown(self, monkeypatch):
        estimate = self._run_estimate(monkeypatch, _fake_silo(), self._make_fake_rag(), price=None)
        assert estimate["estimated_cost_usd"] is None

    def test_non_lightrag_silo_refuses(self, monkeypatch):
        with pytest.raises(ConflictError) as exc_info:
            self._run_estimate(monkeypatch, _fake_silo(vector_db_type="PGVECTOR"), self._make_fake_rag())
        assert exc_info.value.error_code == "SILO_NOT_LIGHTRAG"


# ---------------------------------------------------------------------------
# (b) start_rebuild concurrency guard
# ---------------------------------------------------------------------------

class TestSampleEmbedRate:
    def test_mimics_the_flush_batching(self, monkeypatch):
        """The probe must measure the rate the rebuild's flush achieves:
        concurrent batches of embedding_batch_num texts, not one big call
        (a single 128-text call measured 5x the real flush throughput)."""
        import tools.embeddingTools as emb_tools

        calls = []

        class FakeModel:
            async def aembed_documents(self, texts):
                calls.append(len(texts))
                return [[0.0] * 8 for _ in texts]

        monkeypatch.setattr(emb_tools, "get_embeddings_model", lambda s: FakeModel())
        silo = MagicMock()
        silo.embedding_service = MagicMock()

        rate = LightRagRebuildService._sample_embed_chars_per_second(silo)

        assert calls and all(n <= 10 for n in calls)
        assert len(calls) == (128 + 9) // 10  # 13 concurrent batches
        assert rate > 0


class TestStartRebuild:
    def test_refuses_when_a_rebuild_is_already_running(self, monkeypatch):
        session = _patch_db_session(monkeypatch)
        silo = _fake_silo()
        silo.rebuild_state = "running"
        session.query.return_value.filter.return_value.first.return_value = silo
        session.query.return_value.filter.return_value.update.return_value = 0  # guarded UPDATE matched nothing

        with pytest.raises(ConflictError) as exc_info:
            LightRagRebuildService.start_rebuild(session, 66)
        assert exc_info.value.error_code == "SILO_REBUILD_RUNNING"

    def test_second_racing_start_loses_the_conditional_update(self, monkeypatch):
        """Two workers: only the one whose UPDATE matches rebuild_state IS NULL wins."""
        session = _patch_db_session(monkeypatch)
        silo = _fake_silo()
        session.query.return_value.filter.return_value.first.return_value = silo
        session.query.return_value.filter.return_value.update.return_value = 0  # raced away

        with pytest.raises(ConflictError):
            LightRagRebuildService.start_rebuild(session, 66)

    def test_winning_start_spawns_the_worker_thread(self, monkeypatch):
        session = _patch_db_session(monkeypatch)
        silo = _fake_silo()
        session.query.return_value.filter.return_value.first.return_value = silo
        session.query.return_value.filter.return_value.update.return_value = 1

        thread = MagicMock()
        monkeypatch.setattr(module.threading, "Thread", MagicMock(return_value=thread))

        with patch("services.lightrag_rebuild_service.ensure_lightrag_services_reachable"):
            result = LightRagRebuildService.start_rebuild(session, 66)

        assert result == {"already_running": False}
        assert thread.start.called

    def test_preflight_failure_clears_the_running_state(self, monkeypatch):
        session = _patch_db_session(monkeypatch)
        silo = _fake_silo()
        session.query.return_value.filter.return_value.first.return_value = silo
        session.query.return_value.filter.return_value.update.return_value = 1

        with patch("services.lightrag_rebuild_service.ensure_lightrag_services_reachable",
                   side_effect=Exception("embedding dead")):
            with pytest.raises(Exception, match="embedding dead"):
                LightRagRebuildService.start_rebuild(session, 66)

        # the clearing update must set rebuild_state back to NULL
        update_values = session.query.return_value.filter.return_value.update.call_args_list[-1].args[0]
        assert update_values["rebuild_state"] is None


# ---------------------------------------------------------------------------
# (c)/(d) the worker run
# ---------------------------------------------------------------------------

class TestRunRebuild:
    def _run(self, monkeypatch, run_raises=None):
        session = _patch_db_session(monkeypatch)
        silo = _fake_silo()
        silo.rebuild_state = "running"
        session.query.return_value.filter.return_value.first.return_value = silo

        rag = _fake_rag([], {}, [], [])
        store = MagicMock()
        store._get_rag_instance.return_value = rag
        if run_raises:
            store._run_on_collection_loop.side_effect = run_raises
        else:
            store._run_on_collection_loop.side_effect = lambda c, coro: asyncio.run(coro)
        monkeypatch.setattr(LightRagRebuildService, "_open_store", staticmethod(lambda s: store))

        import lightrag.tools.rebuild_vdb as rvdb
        rvdb_mocks = {}
        for name in ("rebuild_entities_vdb", "rebuild_relationships_vdb", "rebuild_chunks_vdb"):
            rvdb_mocks[name] = MagicMock(side_effect=AsyncCounter(name))
            setattr(rvdb, name, rvdb_mocks[name])
        progress = []
        monkeypatch.setattr(
            LightRagRebuildService, "_set_rebuild_progress",
            staticmethod(lambda silo_id, stage, done, total, started_at: progress.append((stage, done, total))),
        )
        monkeypatch.setattr(module.ServiceHealthService, "record_success", staticmethod(lambda *a: None))

        LightRagRebuildService._run_rebuild(66)
        self._last_rag = rag
        self._rvdb_mocks = rvdb_mocks
        return session, progress

    def test_success_clears_state_and_last_error(self, monkeypatch):
        session, progress = self._run(monkeypatch)
        updates = [c.args[0] for c in session.query.return_value.filter.return_value.update.call_args_list]
        final = updates[-1]
        assert final["rebuild_state"] is None
        assert final["last_error"] is None

    def test_uses_the_158_config_builder(self, monkeypatch):
        # 1.5.8 removed rag.global_config; the config must come from the builder
        self._run(monkeypatch)
        self._last_rag._build_global_config.called is True
        assert self._rvdb_mocks["rebuild_entities_vdb"].call_args.args[2] == {"fake": True}

    def test_progress_was_reported(self, monkeypatch):
        session, progress = self._run(monkeypatch)
        assert ("entities", 1, 1) in progress

    def test_failure_records_last_error_and_clears_state(self, monkeypatch):
        session, _ = self._run(monkeypatch, run_raises=RuntimeError("boom"))
        updates = [c.args[0] for c in session.query.return_value.filter.return_value.update.call_args_list]
        final = updates[-1]
        assert final["rebuild_state"] is None
        assert "Vector rebuild failed" in final["last_error"]
        assert "last_error_at" in final


class AsyncCounter:
    """Async rebuild stand-in that records its name and yields fake stats."""
    def __init__(self, name):
        self.name = name

    async def __call__(self, *args, **kwargs):
        cb = kwargs.get("progress_callback")
        if cb:
            cb(1, 1)
        return {"label": self.name, "count": 1}


def test_rebuild_status_reports_the_failure(monkeypatch):
    """A finished rebuild reports its failure so the panel shows it instead of a success note."""
    session = _patch_db_session(monkeypatch)
    silo = _fake_silo()
    silo.rebuild_state = None
    silo.last_error = "Vector rebuild failed: boom"
    session.query.return_value.filter.return_value.first.return_value = silo

    status = LightRagRebuildService.rebuild_status(session, silo)
    assert status["running"] is False
    assert status["error"] == "Vector rebuild failed: boom"


class TestStaleRunningRecovery:
    def _running_silo(self, progress: str):
        session = _patch_db_session(MagicMock())  # placeholder; replaced below
        return session

    def test_orphaned_run_older_than_the_cutoff_is_released(self, monkeypatch):
        session = _patch_db_session(monkeypatch)
        silo = _fake_silo()
        silo.rebuild_state = "running"
        old = (module.datetime.now() - module._REBUILD_STALE_AFTER - module.timedelta(hours=1)).isoformat()
        silo.rebuild_progress = module.json.dumps({"started_at": old})
        session.query.return_value.filter.return_value.first.return_value = silo
        session.query.return_value.filter.return_value.update.side_effect = [1, 1]  # clear, then claim

        thread = MagicMock()
        monkeypatch.setattr(module.threading, "Thread", MagicMock(return_value=thread))
        with patch("services.lightrag_rebuild_service.ensure_lightrag_services_reachable"):
            result = LightRagRebuildService.start_rebuild(session, 66)

        assert result == {"already_running": False}
        assert thread.start.called

    def test_recent_run_stays_blocked(self, monkeypatch):
        session = _patch_db_session(monkeypatch)
        silo = _fake_silo()
        silo.rebuild_state = "running"
        recent = (module.datetime.now() - module.timedelta(minutes=5)).isoformat()
        silo.rebuild_progress = module.json.dumps({"started_at": recent})
        session.query.return_value.filter.return_value.first.return_value = silo
        session.query.return_value.filter.return_value.update.return_value = 0  # claim matches nothing

        with pytest.raises(ConflictError) as exc_info:
            LightRagRebuildService.start_rebuild(session, 66)
        assert exc_info.value.error_code == "SILO_REBUILD_RUNNING"

    def test_run_without_a_readable_start_stays_blocked(self, monkeypatch):
        """Legacy rows (or unreadable payloads) keep blocking: never steal a live run."""
        session = _patch_db_session(monkeypatch)
        silo = _fake_silo()
        silo.rebuild_state = "running"
        silo.rebuild_progress = "not json"
        session.query.return_value.filter.return_value.first.return_value = silo
        session.query.return_value.filter.return_value.update.return_value = 0

        with pytest.raises(ConflictError):
            LightRagRebuildService.start_rebuild(session, 66)

    def test_thread_start_failure_releases_the_claim(self, monkeypatch):
        session = _patch_db_session(monkeypatch)
        silo = _fake_silo()
        session.query.return_value.filter.return_value.first.return_value = silo
        session.query.return_value.filter.return_value.update.return_value = 1

        monkeypatch.setattr(
            module.threading, "Thread",
            MagicMock(side_effect=RuntimeError("can not start new thread")),
        )
        with patch("services.lightrag_rebuild_service.ensure_lightrag_services_reachable"):
            with pytest.raises(RuntimeError, match="can not start new thread"):
                LightRagRebuildService.start_rebuild(session, 66)

        update_values = session.query.return_value.filter.return_value.update.call_args_list[-1].args[0]
        assert update_values["rebuild_state"] is None

    def test_claim_writes_the_start_timestamp(self, monkeypatch):
        session = _patch_db_session(monkeypatch)
        silo = _fake_silo()
        session.query.return_value.filter.return_value.first.return_value = silo
        session.query.return_value.filter.return_value.update.return_value = 1

        thread = MagicMock()
        monkeypatch.setattr(module.threading, "Thread", MagicMock(return_value=thread))
        with patch("services.lightrag_rebuild_service.ensure_lightrag_services_reachable"):
            LightRagRebuildService.start_rebuild(session, 66)

        claim_values = session.query.return_value.filter.return_value.update.call_args_list[0].args[0]
        assert module._rebuild_started_at(claim_values["rebuild_progress"]) is not None

    def test_rebuild_status_hides_the_bare_claim_marker(self):
        session = _patch_db_session(MagicMock())
        silo = _fake_silo()
        silo.rebuild_state = "running"
        silo.rebuild_progress = module._rebuild_progress_claim()
        status = LightRagRebuildService.rebuild_status(session, silo)
        assert status["running"] is True
        assert status["progress"] is None

class TestCheckVectorConsistency:
    """The cheap graph-vs-vectors check: rule, guards, persistence, fail-open."""

    def _silo(self, vector_db_type="LIGHTRAG", rebuild_state=None, embedding_desc="BAAI/bge-m3"):
        silo = _fake_silo()
        silo.vector_db_type = vector_db_type
        silo.rebuild_state = rebuild_state
        silo.embedding_service = SimpleNamespace(
            service_id=2, name="emb", description=embedding_desc, embedding_service_id=2,
        )
        return silo

    def _patch_counts(self, monkeypatch, expected=None, actual=None):
        monkeypatch.setattr(LightRagRebuildService, "_expected_counts", staticmethod(
            lambda silo, db: expected))
        monkeypatch.setattr(LightRagRebuildService, "_vector_counts", staticmethod(
            lambda silo, db: actual))
        db = MagicMock()
        return db, None

    def test_flags_missing_when_all_vectors_gone(self, monkeypatch):
        silo = self._silo()
        db, _ = self._patch_counts(
            monkeypatch,
            expected={"entities": 407, "relations": 2519, "chunks": 452},
            actual={"entities": 0, "relations": 0, "chunks": 0},
        )
        result = LightRagRebuildService.check_vector_consistency(silo, db)
        assert result["state"] == "missing"
        assert result["expected"]["entities"] == 407

    def test_skips_while_ingestion_in_flight(self, monkeypatch):
        # _expected_counts returns None when unfinished doc_status rows exist.
        silo = self._silo()
        db, _ = self._patch_counts(monkeypatch, expected=None)
        assert LightRagRebuildService.check_vector_consistency(silo, db) is None

    def test_skips_while_rebuild_running(self, monkeypatch):
        silo = self._silo(rebuild_state="running")
        db, _ = self._patch_counts(
            monkeypatch,
            expected={"entities": 5, "relations": 2, "chunks": 3},
            actual={"entities": 0, "relations": 0, "chunks": 0},
        )
        assert LightRagRebuildService.check_vector_consistency(silo, db) is None

    def test_skips_non_lightrag_silos(self, monkeypatch):
        silo = self._silo(vector_db_type="PGVECTOR")
        db, _ = self._patch_counts(monkeypatch)
        assert LightRagRebuildService.check_vector_consistency(silo, db) is None

    def test_healthy_when_counts_match(self, monkeypatch):
        silo = self._silo()
        db, _ = self._patch_counts(
            monkeypatch,
            expected={"entities": 407, "relations": 2519, "chunks": 452},
            actual={"entities": 407, "relations": 2519, "chunks": 452},
        )
        assert LightRagRebuildService.check_vector_consistency(silo, db) is None

    def test_flags_partial_deletion_below_half(self, monkeypatch):
        silo = self._silo()
        db, _ = self._patch_counts(
            monkeypatch,
            expected={"entities": 407, "relations": 2519, "chunks": 452},
            actual={"entities": 160, "relations": 2519, "chunks": 452},
        )
        result = LightRagRebuildService.check_vector_consistency(silo, db)
        assert result["state"] == "missing"

    def test_empty_graph_never_flags(self, monkeypatch):
        silo = self._silo()
        db, _ = self._patch_counts(
            monkeypatch,
            expected={"entities": 0, "relations": 0, "chunks": 0},
            actual={"entities": 0, "relations": 0, "chunks": 0},
        )
        assert LightRagRebuildService.check_vector_consistency(silo, db) is None

    def test_backend_failure_fails_open(self, monkeypatch):
        silo = self._silo()
        monkeypatch.setattr(LightRagRebuildService, "_expected_counts", staticmethod(
            lambda silo, db: {"entities": 5, "relations": 1, "chunks": 2}))
        monkeypatch.setattr(LightRagRebuildService, "_vector_counts", staticmethod(
            lambda silo, db: None))
        assert LightRagRebuildService.check_vector_consistency(silo, MagicMock()) is None

    def test_detection_persists_last_error_only_when_unset(self, monkeypatch):
        silo = self._silo()
        db, _ = self._patch_counts(
            monkeypatch,
            expected={"entities": 5, "relations": 2, "chunks": 3},
            actual={"entities": 0, "relations": 0, "chunks": 0},
        )
        session = MagicMock()
        session.query.return_value.filter.return_value.scalar.return_value = None
        monkeypatch.setattr(module, "SessionLocal", MagicMock(return_value=session))
        LightRagRebuildService.check_vector_consistency(silo, MagicMock())
        written = session.query.return_value.filter.return_value.update.call_args[0][0]
        assert "LightRAG index inconsistent" in written["last_error"]
        assert written["last_error_at"] is not None

        # Second pass: an error already recorded is never clobbered.
        update_mock = session.query.return_value.filter.return_value.update
        update_mock.reset_mock()
        session.query.return_value.filter.return_value.scalar.return_value = (
            "Vector rebuild failed: something else"
        )
        LightRagRebuildService.check_vector_consistency(silo, MagicMock())
        update_mock.assert_not_called()

    def test_detection_not_persisted_when_healthy(self, monkeypatch):
        silo = self._silo()
        db, _ = self._patch_counts(monkeypatch,
                                   expected={"entities": 3, "relations": 1, "chunks": 2},
                                   actual={"entities": 3, "relations": 1, "chunks": 2})
        session = MagicMock()
        monkeypatch.setattr(module, "SessionLocal", MagicMock(return_value=session))
        LightRagRebuildService.check_vector_consistency(silo, MagicMock())
        session.query.assert_not_called()
