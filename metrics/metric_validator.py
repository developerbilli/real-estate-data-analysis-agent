"""Metric validation: columns, types, denominators, nulls, and deduplication."""

from typing import Any, Dict, List, Optional, Set, Tuple


def deduplicate_by_id(rows: List[Dict[str, Any]], id_col: str) -> Tuple[List[Dict[str, Any]], int]:
    """Return unique rows by id_col and the count of duplicates removed."""
    seen: Set[str] = set()
    unique: List[Dict[str, Any]] = []
    dups = 0
    for r in rows:
        key = str(r.get(id_col, "")).strip()
        if not key or key in seen:
            dups += 1
            continue
        seen.add(key)
        unique.append(r)
    return unique, dups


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
