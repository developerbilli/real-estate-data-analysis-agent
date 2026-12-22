"""Tests for Geospatial, Forecasting, and Executive Reporting modules."""

from intelligence.executive_report import ExecutiveReport
from intelligence.forecasting import forecast_inventory_depletion
from intelligence.geospatial import haversine_km


def test_geospatial_and_forecasting():
    dist = haversine_km(23.0225, 72.5714, 23.0300, 72.5000)
    assert 7.0 <= dist <= 8.0

    fc = forecast_inventory_depletion(available_units=100, monthly_sales_velocity=10.0)
    assert fc.months_to_deplete == 10.0
    assert fc.low_estimate_months == 8.0
    assert fc.high_estimate_months == 12.0

    fc_zero = forecast_inventory_depletion(available_units=100, monthly_sales_velocity=0.0)
    assert fc_zero.status == "zero_velocity"
    assert fc_zero.months_to_deplete is None

    rep = ExecutiveReport(
        title="Q4 Ahmedabad Market Brief",
        dataset_ids=["ds_001"],
        methodology="Deterministic unit-level aggregation",
        data_freshness="2026-12-22",
        key_metrics={"available_units": 100},
        assumptions=["Active listings reflect current supply"],
        limitations=["Excludes off-market inventory"],
    )
    assert rep.title == "Q4 Ahmedabad Market Brief"

