"""Deterministic inventory calculations using distinct unit_id counts."""

from collections import defaultdict
from typing import Any, Dict, List

from .metric_validator import deduplicate_by_id


def compute_inventory_summary(unit_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    unique_units, dups_removed = deduplicate_by_id(unit_rows, "unit_id")
    available = sum(1 for r in unique_units if str(r.get("availability_status", "")).strip().lower() == "available")
    sold = sum(1 for r in unique_units if str(r.get("availability_status", "")).strip().lower() == "sold")
    reserved = sum(1 for r in unique_units if str(r.get("availability_status", "")).strip().lower() == "reserved")
    other = len(unique_units) - (available + sold + reserved)
    unsold = available + reserved  # Explicit definition: Available + Reserved

    return {
        "total_units": len(unique_units),
        "available_units": available,
        "sold_units": sold,
        "reserved_units": reserved,
        "other_units": other,
        "unsold_units": unsold,
        "duplicates_removed": dups_removed,
    }


def compute_area_wise_inventory(
    unit_rows: List[Dict[str, Any]],
    project_rows: List[Dict[str, Any]],
) -> Dict[str, Dict[str, int]]:
    unique_units, _ = deduplicate_by_id(unit_rows, "unit_id")
    proj_locality = {str(p.get("project_id", "")).strip(): str(p.get("locality", "Unknown")).strip() for p in project_rows}

    area_stats: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total_units": 0, "available_units": 0, "sold_units": 0})
    for u in unique_units:
        loc = proj_locality.get(str(u.get("project_id", "")).strip(), "Unknown")
        status = str(u.get("availability_status", "")).strip()
        area_stats[loc]["total_units"] += 1
        if status == "Available":
            area_stats[loc]["available_units"] += 1
        elif status == "Sold":
            area_stats[loc]["sold_units"] += 1

    return dict(area_stats)

