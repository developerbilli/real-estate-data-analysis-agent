"""Deterministic sales, absorption, and time-series metrics."""

from collections import defaultdict
from typing import Any, Dict, List, Optional

from .metric_validator import deduplicate_by_id, safe_divide


def compute_sales_absorption_rate(units_sold: int, avg_available_inventory: float) -> Optional[float]:
    ratio, status = safe_divide(float(units_sold), float(avg_available_inventory))
    if status != "ok" or ratio is None:
        return None
    return round(ratio * 100.0, 2)


def compute_period_absorption_rate(
    transaction_rows: List[Dict[str, Any]],
    period_start: str,
    period_end: str,
    beginning_available_inventory: float,
    ending_available_inventory: float,
) -> Optional[float]:
    """Compute (Units sold during [period_start, period_end] / Avg available inventory) * 100."""
    sold_units = {
        str(t.get("unit_id", "")).strip()
        for t in transaction_rows
        if period_start <= str(t.get("transaction_date", "")).strip() <= period_end
        and str(t.get("unit_id", "")).strip()
    }
    avg_available = (float(beginning_available_inventory) + float(ending_available_inventory)) / 2.0
    return compute_sales_absorption_rate(len(sold_units), avg_available)


def compute_sales_by_dimension(
    transaction_rows: List[Dict[str, Any]],
    unit_rows: List[Dict[str, Any]],
    project_rows: List[Dict[str, Any]],
    dimension: str,
) -> Dict[str, Dict[str, float]]:
    unique_txns, _ = deduplicate_by_id(transaction_rows, "transaction_id")
    unit_to_proj = {str(u.get("unit_id", "")).strip(): str(u.get("project_id", "")).strip() for u in unit_rows}
    proj_to_dim = {str(p.get("project_id", "")).strip(): str(p.get(dimension, "Unknown")).strip() for p in project_rows}

    agg: Dict[str, Dict[str, float]] = defaultdict(lambda: {"sales_count": 0, "sales_value": 0.0})
    for t in unique_txns:
        pid = unit_to_proj.get(str(t.get("unit_id", "")).strip(), "")
        dim_val = proj_to_dim.get(pid, "Unknown")
        try:
            price = float(t.get("transaction_price", 0))
        except (TypeError, ValueError):
            price = 0.0
        agg[dim_val]["sales_count"] += 1
        agg[dim_val]["sales_value"] += price

    return {k: {"sales_count": int(v["sales_count"]), "sales_value": round(v["sales_value"], 2)} for k, v in agg.items()}


def _is_consecutive_month(prev_ym: str, curr_ym: str) -> bool:
    try:
        py, pm = int(prev_ym[:4]), int(prev_ym[5:7])
        cy, cm = int(curr_ym[:4]), int(curr_ym[5:7])
        return (cy * 12 + cm) - (py * 12 + pm) == 1
    except (ValueError, IndexError):
        return False


def compute_monthly_sales_and_price_growth(transaction_rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    unique_txns, _ = deduplicate_by_id(transaction_rows, "transaction_id")
    by_month: Dict[str, List[float]] = defaultdict(list)

    for t in unique_txns:
        dt = str(t.get("transaction_date", "")).strip()
        if len(dt) < 7:
            continue
        ym = dt[:7]
        try:
            price = float(t.get("transaction_price", 0))
        except (TypeError, ValueError):
            continue
        if price > 0:
            by_month[ym].append(price)

    months = sorted(by_month.keys())
    if len(months) < 2:
        return {"mom_price_change_pct": None, "monthly_sales_growth_pct": None, "months_analyzed": months}

    prev_m, curr_m = months[-2], months[-1]
    if not _is_consecutive_month(prev_m, curr_m):
        return {
            "mom_price_change_pct": None,
            "monthly_sales_growth_pct": None,
            "months_analyzed": [prev_m, curr_m],
            "limitation": f"Non-consecutive months ({prev_m} -> {curr_m}); true MoM unavailable.",
        }
    prev_avg = sum(by_month[prev_m]) / len(by_month[prev_m])
    curr_avg = sum(by_month[curr_m]) / len(by_month[curr_m])

    price_chg, p_status = safe_divide(curr_avg - prev_avg, prev_avg)
    sales_chg, s_status = safe_divide(len(by_month[curr_m]) - len(by_month[prev_m]), float(len(by_month[prev_m])))

    return {
        "mom_price_change_pct": round(price_chg * 100, 2) if p_status == "ok" and price_chg is not None else None,
        "monthly_sales_growth_pct": round(sales_chg * 100, 2) if s_status == "ok" and sales_chg is not None else None,
        "months_analyzed": [prev_m, curr_m],
    }

