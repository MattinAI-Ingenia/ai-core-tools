"""Pure fact-cap logic (effective values, eviction order, protected ids, eviction plan)."""
import ast
import sys
import typing
from pathlib import Path

import pytest

from schemas.memory_schemas import MemoryCapStrategy

from tools.memory import fact_cap
from tools.memory.fact_cap import (
    CAP_STRATEGIES, Fact, eviction_order, fact_age, fact_from_metadata, plan_eviction, protected_ids, valid_recall_count, valid_score,
)


def _mk(rows, strategy):
    return [f.id for f in eviction_order([fact_from_metadata(i, md) for i, md in rows], strategy)]


# ---- age, validity ----

def test_fact_age():
    assert fact_age({"last_seen_at": "b", "created_at": "a"}) == "b"
    assert fact_age({"created_at": "a"}) == "a"
    assert fact_age({}) is None and fact_age(None) is None
    assert fact_age({"last_seen_at": None, "created_at": "a"}) == "a"
    assert fact_age({"last_seen_at": None, "created_at": None}) is None


@pytest.mark.parametrize("value,score,count", [
    (1, 1, 1), (5, 5, 5), (0, None, 0), (6, None, 6), (-1, None, None), (True, None, None), ("5", None, None),
    (4.5, None, None), (None, None, None)])
def test_valid_score_and_recall_count(value, score, count):
    assert valid_score(value) == score
    assert valid_recall_count(value) == count


def test_fact_from_metadata_effective_values():
    assert fact_from_metadata(7, {"score": "x", "recall_count": -1, "created_at": "a"}) == Fact("7", "a", 3, 0)
    assert fact_from_metadata("i", None) == Fact("i", None, 3, 0)
    assert fact_from_metadata("i", {"score": 5, "recall_count": 9}) == Fact("i", None, 5, 9)


# ---- oldest (AC-2) ----

def test_oldest_order_ignores_score():
    rows = [("b", {"created_at": "2026-02", "score": 1}), ("a", {"created_at": "2026-02", "score": 5}),
            ("z", {}), ("c", {"created_at": "2026-01"}), ("10a", {"created_at": "2026-03"}),
            ("1-z", {"created_at": "2026-03"})]
    assert _mk(rows, "oldest") == ["z", "c", "a", "b", "1-z", "10a"]


def test_oldest_uses_touched_age():
    rows = [("a", {"created_at": "2026-01", "last_seen_at": "2026-06"}), ("b", {"created_at": "2026-03"})]
    assert _mk(rows, "oldest") == ["b", "a"]


# ---- least_useful (AC-15, AC-17) ----

def test_least_useful_order_with_malformed_values():
    rows = [("s5", {"score": 5}), ("s4", {"score": 4, "created_at": "2026-01"}),
            ("tr", {"score": True, "created_at": "2026-02"}),
            ("bad", {"score": "x", "last_seen_at": "2026-05", "created_at": "2026-01"}),
            ("absent", {"created_at": "2026-02"}), ("s7", {"score": 7}),
            ("s2", {"score": 2, "created_at": "2026-03"}), ("s1", {"score": 1, "created_at": "2026-03"})]
    assert _mk(rows, "least_useful") == ["s1", "s2", "s7", "absent", "tr", "bad", "s4", "s5"]


def test_least_useful_ties_older_then_touched_then_id():
    rows = [("new", {"score": 2, "created_at": "2026-05"}), ("old", {"score": 2, "created_at": "2026-01"}),
            ("seen", {"score": 2, "created_at": "2026-01", "last_seen_at": "2026-09"}),
            ("10a", {"score": 4, "created_at": "2026-01"}), ("1-z", {"score": 4, "created_at": "2026-01"})]
    assert _mk(rows, "least_useful") == ["old", "new", "seen", "1-z", "10a"]


# ---- least_recalled (AC-33) ----

def test_least_recalled_order():
    age = {"created_at": "2026-01"}
    rows = [("f", {**age, "recall_count": 5}), ("e", {**age, "recall_count": True}), ("d", {**age, "recall_count": -1}),
            ("c", {**age, "recall_count": "x"}), ("b", age), ("a", {**age, "score": 2, "recall_count": 50}),
            ("g", {**age, "score": 1, "recall_count": 9})]
    assert _mk(rows, "least_recalled") == ["g", "a", "b", "c", "d", "e", "f"]


# ---- protected ids ----

def test_protected_ids():
    ids, scores = ["p0", "p1", "p2", "p3"], [3, 5, 3, 5]
    assert protected_ids("oldest", ids, scores) == ids
    assert protected_ids("least_useful", ids, scores) == []
    assert protected_ids("least_recalled", ids, scores) == ["p1", "p3", "p0", "p2"]


def test_unknown_strategy_raises():
    with pytest.raises(ValueError):
        eviction_order([], "lru")
    with pytest.raises(ValueError):
        protected_ids("merge_oldest", [], [])


# ---- eviction plan ----

def test_eviction_oldest_non_protected():
    ordered = [f"o{i}" for i in range(10)]
    assert plan_eviction(ordered, 13, 10, ["p1", "p2", "p3"]) == ["o0", "o1", "o2"]


def test_eviction_more_inserts_than_cap():
    protected = [f"p{i}" for i in range(15)]
    ordered = [f"o{i}" for i in range(4)] + protected
    got = plan_eviction(ordered, 19, 10, protected)
    assert got == ["o0", "o1", "o2", "o3"] + protected[10:] and 19 - len(got) == 10


def test_eviction_never_deletes_protected_oldest():
    assert plan_eviction(["p", "o1", "o2", "o3"], 4, 3, ["p"]) == ["o1"]


def test_eviction_within_cap():
    assert plan_eviction(["a"], 10, 10, []) == [] and plan_eviction(["a"], 3, 10, []) == []


def test_eviction_ignores_protected_ids_missing_from_the_silo():
    assert plan_eviction(["o0"], 3, 1, ["p0", "p1"]) == ["o0"]


def test_eviction_without_protected_takes_the_first_of_the_order():
    assert plan_eviction(["a", "b", "c", "d"], 4, 2, []) == ["a", "b"]


def test_cap_strategies_match_the_schema_literal():
    assert set(typing.get_args(MemoryCapStrategy)) == set(CAP_STRATEGIES)


def test_fact_cap_is_a_leaf_module():
    tree = ast.parse(Path(fact_cap.__file__).read_text(encoding="utf-8"))
    mods = [n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)]
    mods += [a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names]
    assert mods and all(m.split(".")[0] in sys.stdlib_module_names for m in mods), mods
