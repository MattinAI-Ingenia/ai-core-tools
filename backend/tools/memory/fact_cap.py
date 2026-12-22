"""Pure per-silo fact cap logic: effective values, eviction order, protected ids and eviction plan. No DB, no
network, no project imports (a leaf module): it is the single source of the score and count validity rules, which
the extraction parser, the order, the Qdrant counter and the facts API share and the SQL of
``MemoryRepository.list_pgvector_facts_for_eviction`` replicates with CASE (the SQL copy lives in
``MemoryRepository._effective_score`` / ``_effective_recalls``, used by the eviction order and the recall counter).

Effective values (never an error): score = int 1-5 that is not a bool, else 3; recall count = int >= 0 that is not
a bool, else 0. Age = ``last_seen_at``, else ``created_at``; with neither, the oldest.

Strategies, first to evict first (ties always by id, code-point order = COLLATE "C"):
- ``oldest``: (no age first, age asc, id). Protected: the write's inserts, in extraction order.
- ``least_useful``: (score asc, no age first, age asc, id). Protected: none (new facts compete).
- ``least_recalled``: (score asc, recalls asc, no age first, age asc, id). Protected: the write's inserts, by
  descending score, ties in extraction order.
Protected ids are deleted only if the inserts alone exceed the cap.
"""

from typing import Any, Iterable, List, NamedTuple, Optional, Sequence

CAP_STRATEGIES = ("oldest", "least_useful", "least_recalled")  # = schemas MemoryCapStrategy
DEFAULT_SCORE = 3  # missing or invalid score (D-7, DT-1)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def valid_score(value: Any) -> Optional[int]:
    """``value`` if it is an int 1-5 (not bool, str or float), else None (DT-1)."""
    return value if _is_int(value) and 1 <= value <= 5 else None


def valid_recall_count(value: Any) -> Optional[int]:
    """``value`` if it is an int >= 0 (not bool, str or float), else None (DT-11)."""
    return value if _is_int(value) and value >= 0 else None


class Fact(NamedTuple):
    id: str
    age: Optional[str]
    score: int    # effective (DT-1)
    recalls: int  # effective (DT-11)


def fact_age(metadata: Optional[dict]) -> Optional[str]:
    """last_seen_at if not None, else created_at, as str; None without both (same as SQL COALESCE of ->>)."""
    md = metadata or {}
    for key in ("last_seen_at", "created_at"):
        if md.get(key) is not None:
            return str(md[key])
    return None


def fact_from_metadata(fact_id: Any, metadata: Optional[dict]) -> Fact:
    """A ``Fact`` with the effective score and recall count of a payload."""
    md = metadata or {}
    score, recalls = valid_score(md.get("score")), valid_recall_count(md.get("recall_count"))
    return Fact(str(fact_id), fact_age(md), DEFAULT_SCORE if score is None else score, recalls or 0)


def eviction_order(facts: Iterable[Fact], strategy: str) -> List[Fact]:
    """First to evict first. Same order as ``MemoryRepository.list_pgvector_facts_for_eviction`` (COLLATE "C").

    Raises:
        ValueError: unknown ``strategy``.
    """
    if strategy == "oldest":
        def key(f: Fact):
            return (f.age is not None, f.age or "", f.id)
    elif strategy == "least_useful":
        def key(f: Fact):
            return (f.score, f.age is not None, f.age or "", f.id)
    elif strategy == "least_recalled":
        def key(f: Fact):
            return (f.score, f.recalls, f.age is not None, f.age or "", f.id)
    else:
        raise ValueError(f"unknown cap strategy: {strategy!r}")
    return sorted(facts, key=key)


def protected_ids(strategy: str, inserted_ids: Sequence[str], scores: Sequence[int]) -> List[str]:
    """Protected ids in priority order (DT-7): ``oldest`` = the inserts in extraction order; ``least_useful`` =
    none; ``least_recalled`` = the inserts by descending score, ties in extraction order (stable sort).

    Raises:
        ValueError: unknown ``strategy``.
    """
    if strategy == "oldest":
        return list(inserted_ids)
    if strategy == "least_useful":
        return []
    if strategy == "least_recalled":
        order = sorted(range(len(inserted_ids)), key=lambda i: -scores[i])
        return [inserted_ids[i] for i in order]
    raise ValueError(f"unknown cap strategy: {strategy!r}")


def plan_eviction(ordered_ids: Sequence[str], count: int, cap: int, protected: Sequence[str]) -> List[str]:
    """Ids to delete so the silo keeps exactly min(count, cap) facts. ``ordered_ids``: the silo's facts in the
    strategy's eviction order, at least count - cap + len(protected) of them (or all). ``protected``: the
    ``protected_ids`` of the strategy. The first non-protected go first; if that is
    not enough (more inserts than the cap), the protected beyond the first ``cap`` go too."""
    excess = count - cap
    if excess <= 0:
        return []
    pset = set(protected)
    victims = [i for i in ordered_ids if i not in pset][:excess]
    if len(victims) < excess:
        present = set(ordered_ids)
        victims += [p for p in protected if p in present][cap:]
    return victims
