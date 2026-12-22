"""Unified deterministic metric calculator with full provenance."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

from .inventory_metrics import compute_inventory_summary
from .metric_registry import METRIC_REGISTRY, MetricResult
from .pricing_metrics import compute_pricing_summary
from .sales_metrics import (
    compute_monthly_sales_and_price_growth,
    compute_period_absorption_rate,
)


IMPLEMENTED_METRICS = {
    "total_units",
    "available_units",
    "sold_units",
    "unsold_units",
    "avg_price",
    "median_price",
    "min_price",
    "max_price",
    "avg_price_per_sqft",
    "sales_absorption_rate",
    "mom_price_change_pct",
    "monthly_sales_growth_pct",
}


class MetricCalculator:
    """Computes registered real estate KPIs deterministically with MetricResult provenance."""

    def compute_metric(
        self,
        metric_name: str,
        dataset_id: str,
        unit_rows: List[Dict[str, Any]],
        transaction_rows: Optional[List[Dict[str, Any]]] = None,
        filters_applied: Optional[Dict[str, Any]] = None,
    ) -> MetricResult:
        if metric_name not in METRIC_REGISTRY:
            raise KeyError(f"Metric '{metric_name}' is not in METRIC_REGISTRY.")
        if metric_name not in IMPLEMENTED_METRICS:
            raise NotImplementedError(f"Metric '{metric_name}' is registered but not implemented.")

        meta = METRIC_REGISTRY[metric_name]
        now = datetime.now(timezone.utc).isoformat()
        filters = dict(filters_applied or {})
        limitations: List[str] = []

        # Separate calculation/period parameters from row-level filters
        period_keys = {"period_start", "period_end", "beginning_available_inventory", "ending_available_inventory"}
        row_filters = {k: v for k, v in filters.items() if k not in period_keys}

        # Validate and apply row-level filters before any calculation
        if row_filters and unit_rows:
            sample_cols = set(unit_rows[0].keys())
            for col in row_filters:
                if col not in sample_cols:
                    raise ValueError(f"Unsupported filter column '{col}' for unit_rows.")
            unit_rows = [
                r for r in unit_rows
                if all(str(r.get(k, "")).strip().lower() == str(v).strip().lower() for k, v in row_filters.items())
            ]

        value: Optional[float] = None
        status = "ok"
        source_columns: List[str] = []

        if metric_name in ("total_units", "available_units", "sold_units", "unsold_units"):
            inv = compute_inventory_summary(unit_rows)
            value = float(inv[metric_name])
            source_columns = ["unit_id", "availability_status"]
            if inv["duplicates_removed"] > 0:
                limitations.append(f"Removed {inv['duplicates_removed']} duplicate unit_id(s).")

        elif metric_name in ("avg_price", "median_price", "min_price", "max_price", "avg_price_per_sqft"):
            pr = compute_pricing_summary(unit_rows)
            value = pr[metric_name]
            source_columns = ["unit_id", "price", "area_sqft"]
            if value is None:
                status = "insufficient_data"

        elif metric_name == "sales_absorption_rate":
            source_columns = ["transaction_id", "unit_id", "transaction_date"]
            p_start = filters.get("period_start")
            p_end = filters.get("period_end")
            beg_inv = filters.get("beginning_available_inventory")
            end_inv = filters.get("ending_available_inventory")
            if not (transaction_rows and p_start and p_end and beg_inv is not None and end_inv is not None):
                value = None
                status = "insufficient_data"
                limitations.append(
                    "Time-defined absorption requires transaction_rows, period_start, period_end, "
                    "beginning_available_inventory, and ending_available_inventory."
                )
            else:
                value = compute_period_absorption_rate(
                    transaction_rows=transaction_rows,
                    period_start=str(p_start),
                    period_end=str(p_end),
                    beginning_available_inventory=float(beg_inv),
                    ending_available_inventory=float(end_inv),
                )
                if value is None:
                    status = "invalid_denominator"
                    limitations.append("Average available inventory during period is zero.")

        elif metric_name in ("mom_price_change_pct", "monthly_sales_growth_pct"):
            ts = compute_monthly_sales_and_price_growth(transaction_rows or [])
            value = ts[metric_name]
            source_columns = ["transaction_id", "transaction_date", "transaction_price"]
            if value is None:
                status = "insufficient_data"
                limitations.append("Requires at least 2 distinct months of transaction data.")

        return MetricResult(
            metric_name=metric_name,
            value=value,
            unit=meta["unit"],
            formula=meta["formula"],
            dataset_id=dataset_id,
            source_columns=source_columns,
            filters_applied=filters,
            calculation_timestamp=now,
            status=status,
            limitations=limitations,
        )

