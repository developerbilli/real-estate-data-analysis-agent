"""Tests for Autonomous Data Preparation Engine (Feature Registry & EDA)."""

from data_prep.eda_engine import run_automated_eda
from data_prep.feature_registry import FEATURE_REGISTRY, engineer_features


def test_feature_registry_and_engineering():
    assert "price_per_sqft" in FEATURE_REGISTRY
    assert "inventory_ratio" in FEATURE_REGISTRY
    assert "price_segment" in FEATURE_REGISTRY

    rows = [
        {"unit_id": "U1", "price": 8_500_000, "area_sqft": 1000, "available_units": 40, "total_units": 200, "locality": "Satellite"},
        {"unit_id": "U2", "price": 4_000_000, "area_sqft": 1000, "locality": "Bopal"},
    ]
    out = engineer_features(rows)
    assert out[0]["price_per_sqft"] == 8500.0
    assert out[0]["inventory_ratio"] == 20.0
    assert out[0]["price_segment"] == "Mid-range"
    assert out[1]["price_segment"] == "Budget"


def test_automated_eda_summary():
    rows = [
        {"unit_id": "U1", "price": 8_500_000, "area_sqft": 1000, "locality": "Satellite"},
        {"unit_id": "U2", "price": None, "area_sqft": 1200, "locality": "Bopal"},
    ]
    eda = run_automated_eda(rows)
    assert eda["row_count"] == 2
    assert eda["categories"]["data_quality"]["missing_price_count"] == 1
    assert eda["categories"]["univariate"]["avg_price"] == 8_500_000.0
    assert eda["categories"]["geospatial"]["locality_counts"]["Satellite"] == 1

