"""Unit tests of the memory buffer sweep (settings, retention and flush phases mocked; no lock: the DBOS
``memory-sweep`` queue's concurrency 1 keeps sweeps from overlapping, not this module)."""
import asyncio
import logging
import re
from contextlib import ExitStack
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from services import memory_sweep_worker as worker
from services.system_settings_service import SystemSettingsService


@pytest.fixture(autouse=True)
def _env(monkeypatch):
    monkeypatch.setattr(worker.logger, "propagate", True)
    monkeypatch.setattr("tools.memory.settings.logger.propagate", True)
    monkeypatch.delenv("AICT_AGENT_MEMORY_ENABLED", raising=False)


def _patched(expire=0, flush=None, run=None, timers=(1, 7)):
    """Patch every collaborator of ``sweep_once``; returns the dict of mocks (``with`` over ``.values()``)."""
    return {
        "timers": patch.object(worker, "_read_timers", return_value=timers),
        "expire": patch.object(worker, "_expire_batch",
                               **({"return_value": expire} if isinstance(expire, int) else {"side_effect": expire})),
        "flush": patch.object(worker, "_flush_batches", return_value=flush if flush is not None else []),
        "run": run if run is not None else patch.object(worker, "run_idle_extractions", AsyncMock(return_value=0)),
    }


def _sweep(mocks):
    with ExitStack() as stack:
        m = {k: stack.enter_context(v) for k, v in mocks.items()}
        result = asyncio.run(worker.sweep_once())
    return result, m


def _sweep_lines(caplog):
    return [r for r in caplog.records if r.getMessage().startswith("memory sweep:") and r.levelno == logging.INFO]


class TestSweepOnce:
    def test_failing_retention_does_not_stop_the_flush(self, caplog):  # AC-10
        mocks = _patched(expire=RuntimeError("boom"), flush=[(1, frozenset({2}))],
                         run=patch.object(worker, "run_idle_extractions", AsyncMock(return_value=1)))
        with caplog.at_level(logging.INFO):
            result, m = _sweep(mocks)
        assert result is True
        m["run"].assert_awaited_once_with([(1, frozenset({2}))])
        assert any(r.levelno == logging.WARNING and "RuntimeError" in r.getMessage() for r in caplog.records)
        assert "flushed=1 expired_rows=0" in caplog.text

    def test_failing_flush_does_not_undo_the_retention(self, caplog):  # AC-10
        mocks = _patched(expire=7, run=patch.object(worker, "run_idle_extractions",
                                                    AsyncMock(side_effect=RuntimeError("boom"))))
        with caplog.at_level(logging.INFO):
            result, m = _sweep(mocks)
        assert result is True
        assert any(r.levelno == logging.WARNING and "RuntimeError" in r.getMessage() for r in caplog.records)
        assert "flushed=0 expired_rows=7" in caplog.text

    def test_a_later_batch_failure_keeps_the_committed_batches_in_the_count(self, caplog):  # AC-10
        mocks = _patched(expire=[worker._BATCH, RuntimeError("boom")])
        with caplog.at_level(logging.INFO):
            result, m = _sweep(mocks)
        assert result is True and m["expire"].call_count == 2
        assert any(r.levelno == logging.WARNING and "RuntimeError" in r.getMessage() for r in caplog.records)
        assert "expired_rows=1000" in caplog.text

    def test_retention_repeats_until_a_short_batch(self, caplog):  # AC-14
        with caplog.at_level(logging.INFO):
            _, m = _sweep(_patched(expire=[worker._BATCH, worker._BATCH, 5]))
        assert m["expire"].call_count == 3
        assert "expired_rows=2005" in caplog.text

    def test_kill_switch_keeps_retention_and_skips_the_flush(self, monkeypatch):  # AC-19
        monkeypatch.setenv("AICT_AGENT_MEMORY_ENABLED", "false")
        result, m = _sweep(_patched(expire=3))
        assert result is True
        m["expire"].assert_called_once()
        m["flush"].assert_not_called()
        m["run"].assert_not_called()

    def test_exactly_one_info_line_per_sweep(self, caplog):  # AC-28
        with caplog.at_level(logging.INFO):
            _sweep(_patched(expire=2, timers=(4, 30)))
        (line,) = _sweep_lines(caplog)
        assert re.fullmatch(r"memory sweep: flushed=0 expired_rows=2 idle_flush_hours=4 context_retention_days=30 "
                            r"duration_ms=\d+", line.getMessage())

    def test_the_settings_of_the_sweep_reach_both_phases(self):
        _, m = _sweep(_patched(expire=3, timers=(5, 30)))
        m["expire"].assert_called_once_with(30)
        m["flush"].assert_called_once_with(5)

    def test_idle_flush_hours_zero_turns_the_flush_off(self):
        result, m = _sweep(_patched(expire=3, timers=(0, 7)))
        assert result is True
        m["expire"].assert_called_once_with(7)
        m["flush"].assert_not_called()
        m["run"].assert_not_called()

    def test_a_setting_change_applies_on_the_next_sweep(self):  # AC-12: each sweep_once() re-reads, no caching
        _, first = _sweep(_patched(expire=1, timers=(1, 7)))
        first["expire"].assert_called_once_with(7)
        first["flush"].assert_called_once_with(1)
        _, second = _sweep(_patched(expire=1, timers=(0, 30)))
        second["expire"].assert_called_once_with(30)
        second["flush"].assert_not_called()


class TestSettings:
    def _read(self, monkeypatch, values):
        monkeypatch.setattr(SystemSettingsService, "get_setting", lambda self, key: values[key])
        db = MagicMock()
        return worker._setting(db, *worker.IDLE_FLUSH_HOURS), worker._setting(db, *worker.CONTEXT_RETENTION_DAYS)

    def test_values_in_range_pass_through(self, monkeypatch):
        assert self._read(monkeypatch, {"memory_idle_flush_hours": 0, "memory_context_retention_days": 36500}) == (0, 36500)

    def test_out_of_range_values_are_clamped_with_a_warning(self, monkeypatch, caplog):
        with caplog.at_level(logging.WARNING):
            got = self._read(monkeypatch, {"memory_idle_flush_hours": 72, "memory_context_retention_days": -1})
        assert got == (48, 0)
        assert "memory_idle_flush_hours=72" in caplog.text and "memory_context_retention_days=-1" in caplog.text

    def test_retention_above_the_technical_cap_is_clamped(self, monkeypatch, caplog):
        with caplog.at_level(logging.WARNING):
            got = self._read(monkeypatch, {"memory_idle_flush_hours": 1, "memory_context_retention_days": 100000})
        assert got == (1, 36500)
        assert "memory_context_retention_days=100000" in caplog.text

    def test_unreadable_or_missing_values_use_the_defaults(self, monkeypatch, caplog):
        def boom(self, key):
            raise ValueError("not an integer")
        monkeypatch.setattr(SystemSettingsService, "get_setting", boom)
        db = MagicMock()
        with caplog.at_level(logging.WARNING):
            assert worker._setting(db, *worker.IDLE_FLUSH_HOURS) == 1
        assert "ValueError" in caplog.text and "not an integer" not in caplog.text
        db.rollback.assert_called_once()
        monkeypatch.setattr(SystemSettingsService, "get_setting", lambda self, key: None)
        assert worker._setting(db, *worker.CONTEXT_RETENTION_DAYS) == 7

    def test_system_defaults_declare_both_settings_with_the_same_defaults(self):
        defaults = SystemSettingsService(MagicMock()).load_defaults()
        for key, default, _, _ in (worker.IDLE_FLUSH_HOURS, worker.CONTEXT_RETENTION_DAYS):
            assert defaults[key]["type"] == "integer" and int(defaults[key]["value"]) == default
            assert defaults[key]["category"] == "memory"
