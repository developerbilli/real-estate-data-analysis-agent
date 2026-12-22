"""Deterministic unit-level pricing calculations."""

from collections import defaultdict
from statistics import mean, median
from typing import Any, Dict, List

from .metric_validator import deduplicate_by_id


def compute_pricing_summary(unit_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    unique_units, _ = deduplicate_by_id(unit_rows, "unit_id")
    prices: List[float] = []
    ppsf_vals: List[float] = []

    for u in unique_units:
        try:
            price = float(u.get("price", 0))
            area = float(u.get("area_sqft", 0))
        except (TypeError, ValueError):
            continue
        if price > 0:
            prices.append(price)
            if area > 0:
                ppsf_vals.append(price / area)

    if not prices:
        return {"avg_price": None, "median_price": None, "min_price": None, "max_price": None, "avg_price_per_sqft": None}

    return {
        "avg_price": round(mean(prices), 2),
        "median_price": round(median(prices), 2),
        "min_price": round(min(prices), 2),
        "max_price": round(max(prices), 2),
        "avg_price_per_sqft": round(mean(ppsf_vals), 2) if ppsf_vals else None,
    }


def compute_price_range_by_group(
    unit_rows: List[Dict[str, Any]],
    project_rows: List[Dict[str, Any]],
    group_field: str,
) -> Dict[str, Dict[str, float]]:
    unique_units, _ = deduplicate_by_id(unit_rows, "unit_id")
    proj_map = {str(p.get("project_id", "")).strip(): str(p.get(group_field, "Unknown")).strip() for p in project_rows}

    grouped: Dict[str, List[float]] = defaultdict(list)
    for u in unique_units:
        try:
            price = float(u.get("price", 0))
        except (TypeError, ValueError):
            continue
        if price > 0:
            key = proj_map.get(str(u.get("project_id", "")).strip(), "Unknown")
            grouped[key].append(price)

    return {
        k: {"min": round(min(v), 2), "max": round(max(v), 2), "avg": round(mean(v), 2)}
        for k, v in grouped.items()
    }

