"""Background sweep of the agent-memory turn buffer (``memory_pending_turn``).

Two phases per sweep, under a session advisory lock so only one replica / worker sweeps at a time:

1. retention: deletes CONTEXT rows of (conversation, memory) pairs inactive longer than their effective
   ``context_retention_days``. Never pending or paused rows. Runs even with the kill switch off. Batches of 1000
   with ``SKIP LOCKED``, each in its own short transaction.
2. idle flush (only with the kill switch on): pairs inactive longer than their effective ``idle_flush_hours`` (> 0)
   with completed pending turns are extracted with threshold 1. This is also the retry of skipped or failed
   extractions.

Last activity = newest ``create_date`` of the pair's rows, on the database clock, no index.

The lock lives on a dedicated connection committed right after taking it; PostgreSQL releases it if the process
dies. Sweeps at startup and then every ``AICT_MEMORY_SWEEP_INTERVAL_SECONDS``, counted from the end of the previous
one. No texts, facts, prompts, external ids or hashes are ever logged.
"""
import asyncio
import time
from contextlib import suppress
from typing import List, Optional, Tuple

from db.database import SessionLocal, engine
from repositories.internal_chat_repository import set_local_timeouts
from repositories.memory_repository import MemoryRepository
from services.memory_write_service import run_idle_extractions
from tools.memory.settings import memory_feature_enabled, memory_sweep_interval_seconds
from utils.logger import get_logger

logger = get_logger(__name__)

# Stable 64-bit key for pg_try_advisory_lock: int.from_bytes(b"memswp01", "big"). Never change it.
SWEEP_LOCK_KEY = int.from_bytes(b"memswp01", "big")
_BATCH = 1000
_LOCK_TIMEOUT_MS = 2_000
_STATEMENT_TIMEOUT_MS = 60_000


def _expire_batch() -> int:
    """Delete one batch of expired context rows in its own session and short transaction (runs in a thread).
    One batch per thread call: a shutdown stops after the batch in flight. Returns how many were deleted."""
    db = SessionLocal()
    try:
        set_local_timeouts(db, _LOCK_TIMEOUT_MS, _STATEMENT_TIMEOUT_MS)
        n = MemoryRepository.delete_expired_context(db, _BATCH)
        db.commit()
        return n
    finally:
        db.close()  # rolls back an uncommitted transaction


def _flush_batches() -> List[Tuple[int, frozenset]]:
    """Idle-flush candidates grouped by conversation, oldest first (runs in a thread)."""
    db = SessionLocal()
    try:
        set_local_timeouts(db, _LOCK_TIMEOUT_MS, _STATEMENT_TIMEOUT_MS)
        pairs = MemoryRepository.list_idle_flush_candidates(db)
        db.commit()
    finally:
        db.close()
    grouped: dict = {}
    for conversation_id, memory_id in pairs:
        grouped.setdefault(conversation_id, set()).add(memory_id)
    return [(c, frozenset(m)) for c, m in grouped.items()]


async def sweep_once() -> bool:
    """One sweep. ``False`` (and nothing touched or logged) when another process holds the sweep lock."""
    lock = await asyncio.to_thread(MemoryRepository.try_session_lock, engine, SWEEP_LOCK_KEY)
    if lock is None:
        return False
    start = time.monotonic()
    expired = flushed = 0
    try:
        try:
            while True:  # batches already committed still count if a later one fails
                n = await asyncio.to_thread(_expire_batch)
                expired += n
                if n < _BATCH:
                    break
        except Exception as exc:
            logger.warning("memory sweep: retention failed: %s", type(exc).__name__)
        if memory_feature_enabled():
            try:
                flushed = await run_idle_extractions(await asyncio.to_thread(_flush_batches))
            except Exception as exc:
                logger.warning("memory sweep: idle flush failed: %s", type(exc).__name__)
        logger.info("memory sweep: flushed=%d expired_rows=%d duration_ms=%d",
                    flushed, expired, int((time.monotonic() - start) * 1000))
        return True
    finally:
        await asyncio.to_thread(MemoryRepository.release_session_lock, lock, SWEEP_LOCK_KEY)


async def _loop() -> None:
    interval = memory_sweep_interval_seconds()  # read once: an invalid value warns once, not every hour
    while True:
        try:
            await sweep_once()
        except Exception as exc:  # the loop never dies
            logger.warning("memory sweep failed: %s", type(exc).__name__)
        await asyncio.sleep(interval)


def start_memory_sweep_worker() -> asyncio.Task:
    return asyncio.create_task(_loop(), name="memory-buffer-sweep")


async def stop_memory_sweep_worker(task: Optional[asyncio.Task]) -> None:
    if task is None:
        return
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
