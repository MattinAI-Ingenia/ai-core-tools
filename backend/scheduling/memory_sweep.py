"""DBOS schedule for the memory buffer sweep (``services/memory_sweep_worker.py``)."""

from datetime import datetime
from typing import Any

from services.memory_sweep_worker import sweep_once

try:
    from dbos import DBOS
except ImportError:  # Keeps unit tests and local tooling usable before dependencies are installed.
    DBOS = None

MEMORY_SWEEP_QUEUE = "memory-sweep"
MEMORY_SWEEP_SCHEDULE = "memory-buffer-sweep"

if DBOS is not None:
    @DBOS.workflow(max_recovery_attempts=1)
    async def memory_sweep_workflow(scheduled_time: datetime, context: Any = None) -> None:
        await sweep_once()
else:
    async def memory_sweep_workflow(scheduled_time: datetime, context: Any = None) -> None:
        raise RuntimeError("DBOS is not installed")
