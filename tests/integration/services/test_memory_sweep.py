"""Idle flush / context retention sweep (``services/memory_sweep_worker.py``)."""
import asyncio

import pytest

from db.database import SessionLocal, engine
from repositories.memory_repository import MemoryRepository
from services import memory_sweep_worker
from services.memory_sweep_worker import SWEEP_LOCK_KEY

pytestmark = pytest.mark.integration


def test_sweep_queries_run_and_lock_is_released(test_engine):
    s = SessionLocal()
    try:
        assert isinstance(MemoryRepository.list_idle_flush_candidates(s), list)
        s.rollback()
        assert isinstance(MemoryRepository.delete_expired_context(s, 10), int)
        s.rollback()
    finally:
        s.close()

    assert asyncio.run(memory_sweep_worker.sweep_once()) is True

    lock = MemoryRepository.try_session_lock(engine, SWEEP_LOCK_KEY)
    assert lock is not None
    MemoryRepository.release_session_lock(lock, SWEEP_LOCK_KEY)
