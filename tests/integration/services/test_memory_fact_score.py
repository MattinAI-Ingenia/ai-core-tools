"""Integration tests of the extraction score on a real PGVector: ``metadata.score`` / ``recall_count`` on insert."""
import logging
import re

import pytest

from services import memory_write_service as mws
from tests.integration.services.test_memory_fact_cap import (  # noqa: F401  (helpers)
    OPEN, _all_add, _dup_of, _facts, _seed,
)
from tests.integration.services.test_memory_write_service import (  # noqa: F401  (fixtures + helpers)
    _add, _propagate_logs, _unprocessed, _written, pg_fakes, world,
)

pytestmark = pytest.mark.integration


def _by_text(silo_id):
    return {r[1]: r[2] for r in _facts(silo_id)}


def _silo_of(caplog):
    return int(re.search(r"silo_id=(\d+)", _written(caplog)).group(1))


def test_plain_strings_are_stored_with_the_default_score(world, pg_fakes, caplog):  # AC-10
    w = world
    _add(w, w.m3, 3)
    pg_fakes.facts = ["A fact", "B fact"]
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    md = _by_text(_silo_of(caplog))
    assert md["A fact"]["score"] == 3 and md["B fact"]["score"] == 3
    assert "unscored=2" in _written(caplog)


def test_invalid_output_drops_the_buffer(world, pg_fakes, caplog):  # AC-10
    w = world
    _add(w, w.m3, 3)
    pg_fakes.facts = [{"fact": "A"}]
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    assert "reason=invalid_output" in caplog.text
    assert _unprocessed(w, w.m3) == []


def test_scores_and_zero_recall_count_are_stored_as_json_numbers(world, pg_fakes, caplog):  # AC-11
    w = world
    _add(w, w.m3, 3)
    pg_fakes.facts = [{"text": "A fact", "score": 5}, {"text": "B fact", "score": 2}]
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    sid = _silo_of(caplog)
    md = _by_text(sid)
    assert (md["A fact"]["score"], md["B fact"]["score"]) == (5, 2)
    for m in md.values():
        assert m["recall_count"] == 0 and isinstance(m["score"], int)
        assert {"memory_id", "agent_id", "conversation_id", "created_at"} <= set(m)
    assert "unscored=0" in _written(caplog)


def test_duplicate_touch_keeps_score_and_recall_count(world, pg_fakes, caplog):  # AC-13
    w = world
    sid = _seed(w, w.m3, OPEN, [("Old fact number 0", {"created_at": "2026-01-01T00:00:00", "score": 2,
                                                       "recall_count": 7})])
    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = ["Old fact number 0"], _dup_of("Old fact number 0")
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    md = _by_text(sid)["Old fact number 0"]
    assert md["score"] == 2 and md["recall_count"] == 7 and "last_seen_at" in md


def test_same_text_added_again_overwrites_score_recall_and_age(world, pg_fakes, caplog):  # AC-14
    w = world
    old = "Ane usa Windows 11"
    sid = _seed(w, w.m3, OPEN, [(old, {"created_at": "2026-01-01T00:00:00", "score": 5, "recall_count": 4})])
    _add(w, w.m3, 3)
    pg_fakes.facts, pg_fakes.consolidation = [{"text": old, "score": 2}], _all_add
    with caplog.at_level(logging.INFO):
        mws._extract_conversation(w.conv)
    facts = _by_text(sid)
    assert list(facts) == [old]
    assert facts[old]["score"] == 2 and facts[old]["recall_count"] == 0
    assert facts[old]["created_at"] > "2026-01-01T00:00:00"
