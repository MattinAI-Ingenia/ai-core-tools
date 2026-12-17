"""Pure fact-cap logic (age, order, A eviction)."""
from tools.memory.fact_cap import fact_age, oldest_first, plan_eviction


# ---- age and order ----

def test_fact_age():
    assert fact_age({"last_seen_at": "b", "created_at": "a"}) == "b"
    assert fact_age({"created_at": "a"}) == "a"
    assert fact_age({}) is None and fact_age(None) is None
    assert fact_age({"last_seen_at": None, "created_at": "a"}) == "a"
    assert fact_age({"last_seen_at": None, "created_at": None}) is None


def test_oldest_first_order():
    facts = [("b", "x", "2026-02"), ("a", "x", "2026-02"), ("z", "x", None), ("c", "x", "2026-01"), ("10a", "x", "2026-03"),
             ("1-z", "x", "2026-03")]
    assert [f[0] for f in oldest_first(facts)] == ["z", "c", "a", "b", "1-z", "10a"]


def test_oldest_first_uses_touched_age():
    # a created long ago but seen recently (age = last_seen_at) is newer than b
    a = ("a", "x", fact_age({"created_at": "2026-01", "last_seen_at": "2026-06"}))
    b = ("b", "x", fact_age({"created_at": "2026-03"}))
    assert [f[0] for f in oldest_first([a, b])] == ["b", "a"]


# ---- A ----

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
