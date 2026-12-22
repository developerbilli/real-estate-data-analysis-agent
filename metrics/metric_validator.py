"""Metric validation: columns, types, denominators, nulls, and deduplication."""

from typing import Any, Dict, List, Optional, Set, Tuple


def deduplicate_with_conflict_check(
    rows: List[Dict[str, Any]],
    id_col: str,
) -> Dict[str, Any]:
    """Distinguish missing IDs, exact duplicates, and conflicting duplicates (quarantined)."""
    grouped: Dict[str, List[Dict[str, Any]]] = {}
    missing_ids = 0
    for r in rows:
        key = str(r.get(id_col, "")).strip()
        if not key:
            missing_ids += 1
            continue
        grouped.setdefault(key, []).append(r)

    unique: List[Dict[str, Any]] = []
    exact_dups = 0
    conflicting_ids: List[str] = []

    for key, items in grouped.items():
        first = items[0]
        if all(item == first for item in items[1:]):
            unique.append(first)
            exact_dups += len(items) - 1
        else:
            # Quarantine conflicting duplicates so result never depends on row order
            conflicting_ids.append(key)

    return {
        "unique_rows": unique,
        "exact_duplicates_removed": exact_dups,
        "conflicting_ids": conflicting_ids,
        "missing_ids": missing_ids,
    }


def deduplicate_by_id(rows: List[Dict[str, Any]], id_col: str) -> Tuple[List[Dict[str, Any]], int]:
    """Return unique rows by id_col (quarantining conflicts) and total removed/quarantined count."""
    res = deduplicate_with_conflict_check(rows, id_col)
    removed = res["exact_duplicates_removed"] + len(res["conflicting_ids"]) + res["missing_ids"]
    return res["unique_rows"], removed


def validate_required_columns(rows: List[Dict[str, Any]], required: List[str]) -> List[str]:
    if not rows:
        return ["Dataset has 0 rows."]
    present = set(rows[0].keys())
    missing = [c for c in required if c not in present]
    return [f"Missing required column '{c}'." for c in missing]


def safe_divide(numerator: float, denominator: float) -> Tuple[Optional[float], str]:
    if denominator is None or denominator == 0:
        return None, "invalid_denominator"
    return numerator / denominator, "ok"
