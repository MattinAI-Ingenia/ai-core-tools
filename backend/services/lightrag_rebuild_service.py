"""LightRAG vector rebuild: estimate, start and track (service-failure warnings).

A LightRAG silo whose vectors are gone while its graph survives (``VectorStorageEmptyError``)
is repaired by re-embedding the graph's entities/relationships and the text chunks KV store
— the same job ``lightrag.tools.rebuild_vdb`` performs offline, run here inside the silo's
own collection event loop. The rebuild costs real embedding tokens, so it is never started
automatically: the API first returns an estimate (counts, tokens, seconds, cost from the
``PricingCatalog``), and the user starts it explicitly from the silo repair panel.
"""

import json
import threading
import time
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from fastapi import HTTPException, status as http_status

from db.database import SessionLocal
from models.silo import Silo
from services.silo_service import ensure_lightrag_services_reachable
from services.service_health_service import ServiceHealthService
from utils.error_handlers import ConflictError, NotFoundError
from utils.logger import get_logger

logger = get_logger(__name__)

# The rebuild writes progress as {"stage", "done", "total"} JSON on the silo row.
# done/total are LightRAG batch numbers (batch_size=500), not item counts — the
# frontend labels them as "batch" to avoid "1/1 entities" for 154 entities.
_REBUILD_RUNNING = "running"
# A run stuck in 'running' for longer than this is orphaned (worker process died): it can be
# re-claimed. There is no in-process cleanup — the timestamp rides on rebuild_progress.
_REBUILD_STALE_AFTER = timedelta(hours=24)


def _rebuild_progress_claim() -> str:
    """The rebuild_progress payload written when a run is claimed: its start timestamp."""
    return json.dumps({"started_at": datetime.now().isoformat()})


def _rebuild_started_at(progress: Any) -> Optional[datetime]:
    """The start time stored on the claimed run, or None when it cannot be read."""
    if not progress:
        return None
    try:
        started = json.loads(progress).get("started_at")
        return datetime.fromisoformat(started) if started else None
    except (TypeError, ValueError):
        return None


class LightRagRebuildService:
    """Estimate and run a LightRAG vector rebuild for one silo."""

    # Embeddings issued to measure the service's rate before estimating. Measured
    # against the real rebuild on bge-m3/vLLM: LightRAG's flush embeds with
    # asyncio.gather over EMBEDDING_BATCH_NUM-sized batches (~13k chars/s), while
    # a single big call measures 5-10x that. SAMPLE_SIZE texts split into batches
    # of DEFAULT_EMBEDDING_BATCH_NUM reproduce the flush's throughput.
    SAMPLE_SIZE = 128

    # ------------------------------------------------------------------
    # Estimate
    # ------------------------------------------------------------------

    @staticmethod
    def estimate_rebuild(db, silo) -> Dict[str, Any]:
        """Counts, tokens (≈ chars/4), seconds and cost of a full vector rebuild."""
        LightRagRebuildService._require_lightrag(silo)
        ensure_lightrag_services_reachable(silo, embedding_only=True)
        store = LightRagRebuildService._open_store(silo)
        collection = f"silo_{silo.silo_id}"
        # rebuilding_vector_storage=True: an inconsistent silo must still be openable.
        rag = store._get_rag_instance(collection, rebuilding_vector_storage=True)
        entities, relationships, chunks, chars = store._run_on_collection_loop(
            collection, LightRagRebuildService._collect_source_stats(rag)
        )
        rate = LightRagRebuildService._sample_embed_chars_per_second(silo)
        tokens = chars // 4
        seconds = max(1, round(chars / rate)) if rate > 0 else 0
        return {
            "entities": entities,
            "relationships": relationships,
            "chunks": chunks,
            "estimated_tokens": tokens,
            "estimated_seconds": seconds,
            "estimated_cost_usd": LightRagRebuildService._cost_for(db, silo, tokens),
        }

    @staticmethod
    async def _collect_source_stats(rag) -> tuple:
        """Read the rebuild's own sources (graph nodes/edges, chunks KV) once.

        Mirrors what ``rebuild_vdb`` would re-embed: valid labels/edges/chunks
        only, and the untruncated content lengths as a conservative estimate.
        """
        from lightrag.tools.rebuild_vdb import DEFAULT_BATCH_SIZE, _iter_row_batches, _relation_has_vector

        graph = rag.chunk_entity_relation_graph
        entities = relationships = chunks = 0
        chars = 0

        async for labels in graph.iter_labels(DEFAULT_BATCH_SIZE):
            valid = [str(label) for label in labels if label is not None and str(label).strip()]
            entities += len(valid)
            nodes = await graph.get_nodes_batch(valid)
            for name in valid:
                node = nodes.get(name) or {}
                if isinstance(node, dict):
                    chars += len(name) + len(node.get("description") or "")

        async for edge_batch in graph.iter_edges(DEFAULT_BATCH_SIZE):
            for edge in edge_batch:
                if not _relation_has_vector(edge):
                    continue
                relationships += 1
                chars += sum(
                    len(str(edge.get(field) or "")) for field in ("keywords", "source", "target", "description")
                )

        async for row_batch in _iter_row_batches(rag.text_chunks, DEFAULT_BATCH_SIZE):
            for row in row_batch:
                content = row.get("content") or ""
                if not content:
                    continue
                chunks += 1
                chars += len(content)

        return entities, relationships, chunks, chars

    @staticmethod
    def _sample_embed_chars_per_second(silo) -> float:
        """chars/second the rebuild's flush would achieve: LightRAG flushes
        pending vectors with asyncio.gather over EMBEDDING_BATCH_NUM-sized
        batches, so the probe replicates that pattern instead of one big call.
        """
        import asyncio

        from lightrag.constants import DEFAULT_EMBEDDING_BATCH_NUM
        from tools.embeddingTools import get_embeddings_model

        texts = [f"probe-{i} " + "x" * 200 for i in range(LightRagRebuildService.SAMPLE_SIZE)]
        model = get_embeddings_model(silo.embedding_service)

        async def run():
            batches = [
                texts[i : i + DEFAULT_EMBEDDING_BATCH_NUM]
                for i in range(0, len(texts), DEFAULT_EMBEDDING_BATCH_NUM)
            ]
            await asyncio.gather(*[model.aembed_documents(batch) for batch in batches])

        start = time.perf_counter()
        asyncio.run(run())
        elapsed = max(time.perf_counter() - start, 1e-6)
        return sum(len(t) for t in texts) / elapsed

    @staticmethod
    def _cost_for(db, silo, tokens: int) -> Optional[float]:
        from services.pricing_service import PricingService

        model_name = getattr(silo.embedding_service, "description", None)
        price = PricingService.get_embedding_pricing(db, model_name) if model_name else None
        if price is None:
            return None
        return tokens * price / 1_000_000

    # ------------------------------------------------------------------
    # Start
    # ------------------------------------------------------------------

    @staticmethod
    def start_rebuild(db, silo_id: int) -> Dict[str, Any]:
        """Claim the rebuild (race-safe UPDATE) and launch the worker thread."""
        silo = db.query(Silo).filter(Silo.silo_id == silo_id).first()
        if silo is None:
            raise NotFoundError(f"Silo {silo_id} not found")
        LightRagRebuildService._require_lightrag(silo)

        # An orphaned run (worker died mid-rebuild) older than the stale cutoff is released,
        # so the silo never stays locked forever; the atomic claim below then races normally.
        if silo.rebuild_state == _REBUILD_RUNNING:
            started = _rebuild_started_at(silo.rebuild_progress)
            if started is not None and datetime.now() - started > _REBUILD_STALE_AFTER:
                db.query(Silo).filter(Silo.silo_id == silo_id).update(
                    {"rebuild_state": None, "rebuild_progress": None}, synchronize_session=False
                )
                db.commit()

        rowcount = db.query(Silo).filter(
            Silo.silo_id == silo_id, Silo.rebuild_state.is_(None)
        ).update(
            {"rebuild_state": _REBUILD_RUNNING, "rebuild_progress": _rebuild_progress_claim()},
            synchronize_session=False,
        )
        db.commit()
        if rowcount == 0:
            raise ConflictError(
                "A vector rebuild is already running for this silo.", "SILO_REBUILD_RUNNING"
            )

        try:
            # Fail before the worker starts: a dead service means the rebuild cannot run.
            ensure_lightrag_services_reachable(silo, embedding_only=True)
        except Exception:
            LightRagRebuildService._update_silo(silo_id, {"rebuild_state": None, "rebuild_progress": None})
            raise

        try:
            thread = threading.Thread(target=LightRagRebuildService._run_rebuild, args=(silo_id,), daemon=True)
            thread.start()
        except Exception:
            # No worker will settle the silo: release the claim ourselves.
            LightRagRebuildService._update_silo(silo_id, {"rebuild_state": None, "rebuild_progress": None})
            raise
        return {"already_running": False}

    @staticmethod
    def rebuild_status(db, silo) -> Dict[str, Any]:
        running = silo.rebuild_state == _REBUILD_RUNNING
        progress = None
        if silo.rebuild_progress:
            try:
                progress = json.loads(silo.rebuild_progress)
            except (TypeError, ValueError):
                progress = None
        if progress is not None and "stage" not in progress:
            # Still only the claim marker: no progress written yet.
            progress = None
        # A finished rebuild reports the failure it ended with (if any) so the UI can show it
        # instead of a success message over an index that is still broken.
        error = silo.last_error if not running else None
        return {"running": running, "progress": progress, "error": error}

    # ------------------------------------------------------------------
    # Worker thread
    # ------------------------------------------------------------------

    @staticmethod
    def _run_rebuild(silo_id: int) -> None:
        """Run the three rebuild functions on the silo's collection loop, then settle the silo.

        Own short DB session: this runs detached from any request.
        """
        from models.embedding_service import EmbeddingService  # noqa: WPS433

        db = SessionLocal()
        try:
            silo = db.query(Silo).filter(Silo.silo_id == silo_id).first()
            if silo is None or silo.rebuild_state != _REBUILD_RUNNING:
                return
            store = LightRagRebuildService._open_store(silo)
            collection = f"silo_{silo_id}"
            rag = store._get_rag_instance(collection, rebuilding_vector_storage=True)
            # Release the connection: the rebuild can run for hours and the session is not
            # touched again until the final write (avoids pinning the vacuum horizon).
            db.commit()

            def _read_progress():
                # Fresh short session: this runs on the collection loop's thread, not this one.
                s = SessionLocal()
                try:
                    return s.query(Silo.rebuild_progress).filter(Silo.silo_id == silo_id).scalar()
                finally:
                    s.close()

            async def _run_all():
                from lightrag.tools import rebuild_vdb as rvdb  # noqa: WPS433
                from lightrag.tools.rebuild_vdb import DEFAULT_BATCH_SIZE  # noqa: WPS433

                graph = rag.chunk_entity_relation_graph
                # 1.5.8 removed the global_config attribute; build it once for both vdb rebuilds
                global_config = rag._build_global_config()
                started_at = _rebuild_started_at(_read_progress())
                started_iso = started_at.isoformat() if started_at else datetime.now().isoformat()
                await rvdb.rebuild_entities_vdb(
                    graph, rag.entities_vdb, global_config,
                    progress_callback=LightRagRebuildService._progress_callback(silo_id, "entities", started_iso),
                )
                await rvdb.rebuild_relationships_vdb(
                    graph, rag.relationships_vdb, global_config,
                    progress_callback=LightRagRebuildService._progress_callback(silo_id, "relationships", started_iso),
                )
                await rvdb.rebuild_chunks_vdb(
                    rag.text_chunks, rag.chunks_vdb,
                    batch_size=DEFAULT_BATCH_SIZE,
                    progress_callback=LightRagRebuildService._progress_callback(silo_id, "chunks", started_iso),
                )

            store._run_on_collection_loop(collection, _run_all())

            db.query(Silo).filter(Silo.silo_id == silo_id).update({
                "rebuild_state": None,
                "rebuild_progress": None,
                "last_error": None,
                "last_error_at": None,
            }, synchronize_session=False)
            db.commit()
            ServiceHealthService.record_success(EmbeddingService, silo.embedding_service)
            logger.info("LightRAG vector rebuild finished for silo %s", silo_id)
        except Exception as exc:
            db.rollback()
            summary = LightRagRebuildService._failure_summary(exc)
            LightRagRebuildService._update_silo(silo_id, {
                "rebuild_state": None,
                "rebuild_progress": None,
                "last_error": summary,
                "last_error_at": datetime.now(),
            })
            logger.exception("LightRAG vector rebuild failed for silo %s: %s", silo_id, summary)
        finally:
            db.close()

    @staticmethod
    def _failure_summary(exc: Exception) -> str:
        """One line for Silo.last_error: the provider's message when it is a service fault."""
        try:
            from utils.provider_errors import classify_provider_error

            err = classify_provider_error(exc, "Vector rebuild")
            if err.concerns_service:
                return f"Vector rebuild failed: {err.message}"
        except Exception:
            pass
        return f"Vector rebuild failed: {type(exc).__name__}"

    @staticmethod
    def _progress_callback(silo_id: int, stage: str, started_at: str):
        def report(done: int, total: int) -> None:
            LightRagRebuildService._set_rebuild_progress(silo_id, stage, done, total, started_at)
        return report

    @staticmethod
    def _set_rebuild_progress(silo_id: int, stage: str, done: int, total: int, started_at: str) -> None:
        # started_at rides along in every write so an orphaned run can always be dated.
        LightRagRebuildService._update_silo(silo_id, {
            "rebuild_progress": json.dumps(
                {"stage": stage, "done": done, "total": total, "started_at": started_at}
            ),
        })

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _require_lightrag(silo) -> None:
        from services.silo_service import _resolve_vector_db_type

        if _resolve_vector_db_type(silo) != "LIGHTRAG":
            raise ConflictError(
                "Vector rebuild is only available for LightRAG silos.", "SILO_NOT_LIGHTRAG"
            )

    @staticmethod
    def _open_store(silo):
        from services.silo_service import _get_vector_store

        return _get_vector_store(silo, "LIGHTRAG")

    @staticmethod
    def _update_silo(silo_id: int, values: Dict[str, Any]) -> None:
        """Bulk-update one silo on its own short session (worker threads and callbacks)."""
        db = SessionLocal()
        try:
            db.query(Silo).filter(Silo.silo_id == silo_id).update(values, synchronize_session=False)
            db.commit()
        except Exception as exc:
            db.rollback()
            logger.warning("Could not update rebuild state on silo %s: %s", silo_id, exc)
        finally:
            db.close()

    # ------------------------------------------------------------------
    # Vector-consistency check (graph alive, vectors gone or short)
    # ------------------------------------------------------------------

    @staticmethod
    def check_vector_consistency(silo, db) -> Optional[Dict[str, Any]]:
        """Compare the silo's graph/KV counts against its vector-store counts.

        Returns ``{"state": "missing", "expected": {...}, "actual": {...}}`` when the
        vectors clearly lag the graph, and ``None`` when healthy, not applicable
        (non-LightRAG), the rebuild is running or ingestion is in flight. Any backend
        error fails open (``None``): a probe hiccup must never mark a healthy silo.
        On ``missing`` the silo's ``last_error`` is recorded (only when unset) so the
        list and agent badges light up without a detail-page round trip.
        """
        try:
            if (getattr(silo, "vector_db_type", None) or "").upper() != "LIGHTRAG":
                return None
            if getattr(silo, "rebuild_state", None) == _REBUILD_RUNNING:
                return None
            expected = LightRagRebuildService._expected_counts(silo, db)
            if expected is None:
                return None
            actual = LightRagRebuildService._vector_counts(silo, db)
            if actual is None:
                return None
            if not any(expected.values()):
                return None
            if all(v == 0 for v in actual.values()) or any(
                actual[k] < expected[k] * 0.5 for k in expected if expected[k] > 0
            ):
                detail = {"state": "missing", "expected": expected, "actual": actual}
                LightRagRebuildService._record_vector_inconsistency(silo.silo_id, expected, actual)
                return detail
            return None
        except Exception as exc:
            logger.warning("Vector-consistency check failed for silo %s: %s", getattr(silo, "silo_id", "?"), exc)
            return None

    @staticmethod
    def _expected_counts(silo, db) -> Optional[Dict[str, int]]:
        """Graph and KV counts for the workspace, or None while ingestion is in flight."""
        from sqlalchemy import text  # noqa: WPS433

        workspace = f"silo_{silo.silo_id}"
        with db.get_bind().begin() as conn:
            unfinished = conn.execute(text(
                "SELECT COUNT(*) FROM lightrag_doc_status "
                "WHERE workspace = :ws AND status NOT IN ('processed', 'failed')"
            ), {"ws": workspace}).scalar() or 0
            if unfinished:
                return None  # work in flight: a graph ahead of the vectors is not a defect
            chunks = conn.execute(text(
                "SELECT COUNT(*) FROM lightrag_doc_chunks WHERE workspace = :ws"
            ), {"ws": workspace}).scalar() or 0

        entities = relations = 0
        from services.silo_graph_service import SiloGraphService  # noqa: WPS433

        with SiloGraphService._neo4j_driver() as driver:
            with driver.session() as neo_session:
                nodes = neo_session.run(
                    f"MATCH (n:`{workspace}`) WHERE n.entity_id IS NOT NULL RETURN count(n) AS total"
                ).single()
                entities = nodes["total"] if nodes else 0
                edges = neo_session.run(
                    f"MATCH (a:`{workspace}`)-[r]->(b:`{workspace}`) "
                    "WHERE a.entity_id IS NOT NULL AND b.entity_id IS NOT NULL "
                    "RETURN count(r) AS total"
                ).single()
                relations = edges["total"] if edges else 0
        return {"entities": int(entities), "relations": int(relations), "chunks": int(chunks)}

    @staticmethod
    def _collection_suffix(embedding_service) -> Optional[str]:
        """LightRAG's container-name suffix (``lightrag/base.py:_collection_suffix_for``)."""
        import re  # noqa: WPS433

        model_name = getattr(embedding_service, "description", None)
        if not model_name or not str(model_name).strip():
            return None
        try:
            from tools.embeddingTools import get_embeddings_model  # noqa: WPS433

            dim = len(get_embeddings_model(embedding_service).embed_query("."))
        except Exception as exc:
            logger.warning("Could not probe embedding dim for consistency check: %s", exc)
            return None
        return f"{re.sub(r'[^a-zA-Z0-9_]', '_', str(model_name).strip().lower())}_{dim}d"

    @staticmethod
    def _vector_counts(silo, db) -> Optional[Dict[str, int]]:
        """Per-workspace vector counts in the silo's LightRAG vector backend, None on any error."""
        from sqlalchemy import text  # noqa: WPS433

        suffix = LightRagRebuildService._collection_suffix(silo.embedding_service)
        if not suffix:
            return None
        workspace = f"silo_{silo.silo_id}"
        if (getattr(silo, "lightrag_vector_db_type", None) or "QDRANT").upper() == "QDRANT":
            import config  # noqa: WPS433
            from qdrant_client import QdrantClient  # noqa: WPS433
            from qdrant_client.models import FieldCondition, Filter, MatchValue  # noqa: WPS433

            # LightRAG passes the env value as-is: an empty QDRANT_API_KEY must go
            # out as an empty api-key header (Qdrant with auth configured but an
            # empty key rejects a MISSING header with 401).
            client = QdrantClient(url=getattr(config, "QDRANT_URL", "http://localhost:6333"),
                                  api_key=getattr(config, "QDRANT_API_KEY", "") or "")
            try:
                counts = {}
                # Qdrant namespaces are plural (entities/relationships/chunks).
                for namespace, kind in (("entities", "entities"), ("relationships", "relations"), ("chunks", "chunks")):
                    counts[kind] = int(client.count(
                        f"lightrag_vdb_{namespace}_{suffix}",
                        count_filter=Filter(must=[FieldCondition(
                            key="workspace_id", match=MatchValue(value=workspace))]),
                        exact=True,
                    ).count)
                return counts
            finally:
                client.close()
        # PGVector: LightRAG names its tables in the singular (entity/relation/chunks).
        with db.get_bind().begin() as conn:
            counts = {}
            for table_kind, kind in (("entity", "entities"), ("relation", "relations"), ("chunks", "chunks")):
                row = conn.execute(text(
                    f"SELECT COUNT(*) FROM lightrag_vdb_{table_kind}_{suffix} WHERE workspace = :ws"
                ), {"ws": workspace}).scalar()
                counts[kind] = int(row) if row else 0
            return counts

    @staticmethod
    def _record_vector_inconsistency(silo_id: int, expected: Dict[str, int], actual: Dict[str, int]) -> None:
        """Persist the detection on Silo.last_error — only when nothing is recorded yet."""
        message = (
            f"LightRAG index inconsistent: graph has {expected['entities']} entities, "
            f"{expected['relations']} relations, {expected['chunks']} chunks; vector storage holds "
            f"{actual['entities']} entity, {actual['relations']} relation, {actual['chunks']} chunk vectors."
        )
        db = SessionLocal()
        try:
            current = db.query(Silo.last_error).filter(Silo.silo_id == silo_id).scalar()
            if current:
                return
            db.query(Silo).filter(Silo.silo_id == silo_id).update(
                {"last_error": message, "last_error_at": datetime.now()},
                synchronize_session=False,
            )
            db.commit()
        except Exception as exc:
            db.rollback()
            logger.warning("Could not record vector inconsistency on silo %s: %s", silo_id, exc)
        finally:
            db.close()
