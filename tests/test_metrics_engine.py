"""Unit tests for Phase 5 deterministic metrics engine."""

import pytest

from metrics.calculator import MetricCalculator
from metrics.inventory_metrics import compute_area_wise_inventory, compute_inventory_summary
from metrics.metric_registry import list_metrics_by_category
from metrics.metric_validator import deduplicate_with_conflict_check
from metrics.pricing_metrics import compute_pricing_summary
from metrics.sales_metrics import (
    compute_monthly_sales_and_price_growth,
    compute_period_absorption_rate,
    compute_sales_absorption_rate,
    compute_sales_by_dimension,
)


def test_metric_registry_categories():
    cats = list_metrics_by_category()
    assert "Inventory" in cats
    assert "Pricing" in cats
    assert "Time-series" in cats


def test_inventory_deduplication_and_unsold_definition():
    units = [
        {"unit_id": "U1", "project_id": "P1", "availability_status": "Available"},
        {"unit_id": "U1", "project_id": "P1", "availability_status": "Available"},  # duplicate
        {"unit_id": "U2", "project_id": "P1", "availability_status": "Sold"},
        {"unit_id": "U3", "project_id": "P1", "availability_status": "Reserved"},
    ]
    inv = compute_inventory_summary(units)
    assert inv["total_units"] == 3
    assert inv["available_units"] == 1
    assert inv["sold_units"] == 1
    assert inv["unsold_units"] == 2  # Available + Reserved
    assert inv["duplicates_removed"] == 1


def test_pricing_and_zero_denominator_safety():
    units = [
        {"unit_id": "U1", "price": 5_000_000, "area_sqft": 1000},
        {"unit_id": "U2", "price": 7_000_000, "area_sqft": 1000},
    ]
    pr = compute_pricing_summary(units)
    assert pr["avg_price"] == 6_000_000.0
    assert pr["avg_price_per_sqft"] == 6000.0
    assert compute_sales_absorption_rate(10, 0) is None


def test_calculator_provenance():
    units = [
        {"unit_id": "U1", "availability_status": "Available", "price": 5_000_000, "area_sqft": 1000},
        {"unit_id": "U2", "availability_status": "Sold", "price": 7_000_000, "area_sqft": 1000},
    ]
    calc = MetricCalculator()
    res = calc.compute_metric("avg_price_per_sqft", dataset_id="ds_test_v1", unit_rows=units)
    assert res.value == 6000.0
    assert res.dataset_id == "ds_test_v1"
    assert res.status == "ok"
    assert "price" in res.source_columns

    with pytest.raises(NotImplementedError):
        calc.compute_metric("total_sales_count", dataset_id="ds_test_v1", unit_rows=units)


def test_calculator_applies_filters_before_computation():
    units = [
        {"unit_id": "U1", "locality": "Satellite", "availability_status": "Available", "price": 5_000_000, "area_sqft": 1000},
        {"unit_id": "U2", "locality": "Bopal", "availability_status": "Available", "price": 9_000_000, "area_sqft": 1000},
    ]
    calc = MetricCalculator()
    res = calc.compute_metric(
        "avg_price",
        dataset_id="ds_test_v1",
        unit_rows=units,
        filters_applied={"locality": "Satellite"},
    )
    assert res.value == 5_000_000.0
    assert res.filters_applied == {"locality": "Satellite"}

    with pytest.raises(ValueError, match="Unsupported filter column"):
        calc.compute_metric("avg_price", dataset_id="ds_test_v1", unit_rows=units, filters_applied={"bad_col": "x"})


def test_time_defined_period_absorption_rate():
    txns = [
        {"transaction_id": "T1", "unit_id": "U1", "transaction_date": "2026-01-10"},
        {"transaction_id": "T2", "unit_id": "U2", "transaction_date": "2026-02-15"},
        {"transaction_id": "T3", "unit_id": "U3", "transaction_date": "2026-05-01"},  # outside Q1
    ]
    rate = compute_period_absorption_rate(
        transaction_rows=txns,
        period_start="2026-01-01",
        period_end="2026-03-31",
        beginning_available_inventory=20,
        ending_available_inventory=20,
    )
    assert rate == 10.0  # 2 units sold in Q1 / 20 avg available * 100


def test_mom_rejects_non_consecutive_months():
    txns_gap = [
        {"transaction_id": "T1", "transaction_date": "2026-01-10", "transaction_price": 5_000_000},
        {"transaction_id": "T2", "transaction_date": "2026-03-10", "transaction_price": 6_000_000},
    ]
    res_gap = compute_monthly_sales_and_price_growth(txns_gap)
    assert res_gap["mom_price_change_pct"] is None
    assert "Non-consecutive" in res_gap["limitation"]

    txns_ok = [
        {"transaction_id": "T1", "transaction_date": "2026-01-10", "transaction_price": 5_000_000},
        {"transaction_id": "T2", "transaction_date": "2026-02-10", "transaction_price": 5_500_000},
    ]
    res_ok = compute_monthly_sales_and_price_growth(txns_ok)
    assert res_ok["mom_price_change_pct"] == 10.0


def test_conflicting_duplicate_unit_ids_quarantined():
    rows = [
        {"unit_id": "U1", "availability_status": "Available"},
        {"unit_id": "U1", "availability_status": "Sold"},
        {"unit_id": "U2", "availability_status": "Available"},
        {"unit_id": "U2", "availability_status": "Available"},  # exact duplicate
    ]
    res = deduplicate_with_conflict_check(rows, "unit_id")
    assert res["conflicting_ids"] == ["U1"]
    assert res["exact_duplicates_removed"] == 1
    assert [r["unit_id"] for r in res["unique_rows"]] == ["U2"]

