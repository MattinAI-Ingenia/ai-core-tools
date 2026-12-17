"""Pure per-silo fact cap logic (age of a fact, order, eviction plan of ``oldest``); no DB, no network, no imports
from ``services/``.

- Age of a fact = ``last_seen_at``, else ``created_at``; with neither, the oldest; ties broken by id.
"""

from typing import Any, Iterable, List, Optional, Sequence, Tuple

Fact = Tuple[str, str, Optional[str]]  # (id, text, age)

DEFAULT_SCORE = 3  # missing or invalid score (D-7, DT-1)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def valid_score(value: Any) -> Optional[int]:
    """``value`` if it is an int 1-5 (not bool, str or float), else None (DT-1)."""
    return value if _is_int(value) and 1 <= value <= 5 else None


def fact_age(metadata: Optional[dict]) -> Optional[str]:
    """last_seen_at if not None, else created_at, as str; None without both (same as SQL COALESCE of ->>)."""
    md = metadata or {}
    for key in ("last_seen_at", "created_at"):
        if md.get(key) is not None:
            return str(md[key])
    return None


def oldest_first(facts: Iterable[Fact]) -> List[Fact]:
    """Facts without age first, then ascending age, ties by ascending id (code-point order, = COLLATE "C")."""
    return sorted(facts, key=lambda f: (f[2] is not None, f[2] or "", f[0]))



# ---- A: oldest -------------------------------------------------------------------------------------

def plan_eviction(ordered_ids: Sequence[str], count: int, cap: int, protected: Sequence[str]) -> List[str]:
    """Ids to delete so the silo keeps exactly min(count, cap) facts. ``ordered_ids``: the silo's oldest facts,
    oldest first, at least count - cap + len(protected) of them (or all). ``protected``: ids inserted by this
    write in priority order (extracted, in extraction order). The oldest
    non-protected go first; if that is not enough (more inserts than the cap), the protected beyond the first
    ``cap`` go too."""
    excess = count - cap
    if excess <= 0:
        return []
    pset = set(protected)
    victims = [i for i in ordered_ids if i not in pset][:excess]
    if len(victims) < excess:
        present = set(ordered_ids)
        victims += [p for p in protected if p in present][cap:]
    return victims
