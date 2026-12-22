"""Tests for Phase 14 3-Level Intelligent Data Cleaning Pipeline."""

from data_prep.cleaning_pipeline import run_cleaning_pipeline


def test_phase14_three_level_cleaning_and_provenance():
    raw = [
        {"unit_id": "U1", "availability_status": " available ", "price": "85 lakh", "area_sqft": "1,000 sqft"},
        {"unit_id": "U2", "availability_status": "Sold", "price": -500, "area_sqft": 1000},
        {"unit_id": "U3", "availability_status": "Available", "price": None, "area_sqft": 1200},
    ]
    res = run_cleaning_pipeline(raw)
    assert res.raw_count == 3
    assert len(res.cleaned_rows) == 2
    assert len(res.quarantined_rows) == 1
    assert res.quarantined_rows[0]["unit_id"] == "U2"
    assert res.cleaned_rows[0]["availability_status"] == "Available"
    assert res.cleaned_rows[0]["price"] == 8_500_000.0
    assert res.cleaned_rows[0]["area_sqft"] == 1000.0
    assert len(res.transformation_log) >= 3
    assert any(s["issue"] == "missing_price" for s in res.suggested_fixes)
