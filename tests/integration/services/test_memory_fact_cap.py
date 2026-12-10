"""Integration tests of the per-silo fact cap on a real PGVector (step_005 smoke; step_007 extends this file)."""
import json
import logging
import re

import pytest
from langchain_core.documents import Document

from db.database import SessionLocal
from models.embedding_service import EmbeddingService
from models.memory import Memory
from services import memory_write_service as mws
from services.memory_silo_service import MemorySiloService, SiloKey
from services.silo_service import _get_vector_store
from tests.integration.services.test_memory_write_service import (  # noqa: F401  (fixtures + helpers)
    DetEmbeddings, _add, _context, _decisions, _docs, _propagate_logs, _unprocessed, _update, _written, pg_fakes,
    world,
)

pytestmark = pytest.mark.integration


def test_oldest_cap_keeps_exactly_the_cap(world, pg_fakes, caplog):  # AC-18
    w = world
    _update(Memory, Memory.memory_id, w.m3, max_facts=10)
    old = [f"Old fact number {i}" for i in range(10)]
    s = SessionLocal()
    try:
        silo = MemorySiloService.get_or_create_silo(s, s.get(Memory, w.m3), SiloKey("o", None, None))
        s.commit()
        silo_id = silo.silo_id
        _get_vector_store(vector_db_type="PGVECTOR").index_precomputed(
            f"silo_{silo_id}",
            [Document(id=mws._fact_id(silo_id, t), page_content=t,
                      metadata={"memory_id": w.m3, "created_at": "2026-01-%02dT00:00:00" % (i + 1)})
             for i, t in enumerate(old)],
            DetEmbeddings().embed_documents(old), embedding_service=s.get(EmbeddingService, w.emb))
    finally:
        s.close()
    new = ["New fact A", "New fact B", "New fact C"]
    adds = lambda msgs: json.dumps({"decisions": [  # noqa: E731
        {"new": f"N{n}", "action": "add", "existing": []}
        for n in re.findall(r"^N(\d+):", msgs[1].content, re.M)]})
    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = new, adds
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert _docs(w) == sorted(old[3:] + new) and len(_docs(w)) == 10
    assert "evicted=3" in _written(caplog)
