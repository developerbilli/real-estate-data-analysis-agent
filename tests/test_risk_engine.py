"""Tests for Phase 7 Risk and Anomaly Detection Engine."""

from risk.anomaly_detection import detect_iqr_outliers, detect_zscore_outliers
from risk.risk_scoring import RiskScorer
from risk.risk_taxonomy import RiskThresholds
from risk.risk_validator import RiskValidator


def test_statistical_outliers_and_limitations():
    prices = [50.0, 52.0, 49.0, 51.0, 50.5, 48.5, 51.5, 250.0]  # 250.0 is luxury outlier
    z_out = detect_zscore_outliers(prices, threshold=2.0)
    iqr_out = detect_iqr_outliers(prices)
    assert len(z_out) == 1
    assert z_out[0].value == 250.0
    assert "luxury" in z_out[0].limitation_note.lower()
    assert len(iqr_out) >= 1


def test_location_and_developer_risk_scoring():
    projects = [
        {"project_id": "P1", "locality": "Area X", "developer_id": "DEV-1", "project_status": "Active", "possession_date": "2025-01-01"},
        {"project_id": "P2", "locality": "Area X", "developer_id": "DEV-1", "project_status": "Active", "possession_date": "2025-06-01"},
        {"project_id": "P3", "locality": "Area X", "developer_id": "DEV-1", "project_status": "Active", "possession_date": "2025-09-01"},
    ]
    units = [
        {"unit_id": "U1", "project_id": "P1", "availability_status": "Available"},
        {"unit_id": "U2", "project_id": "P1", "availability_status": "Available"},
        {"unit_id": "U3", "project_id": "P2", "availability_status": "Available"},
        {"unit_id": "U4", "project_id": "P3", "availability_status": "Sold"},
    ]
    scorer = RiskScorer(RiskThresholds(unsold_inventory_ratio=0.70, delayed_projects_threshold=3))
    loc_risks = scorer.evaluate_location_risks(units, projects)
    dev_risks = scorer.evaluate_developer_risks(projects, current_date="2026-12-22")

    assert any(r.category == "Location risk" for r in loc_risks)
    assert any(r.category == "Developer risk" for r in dev_risks)
    assert any("financial distress" in e.lower() for e in dev_risks[0].evidence)


def test_false_positive_management():
    rv = RiskValidator()
    rv.record_decision("RISK-LOC-001", "valid")
    rv.record_decision("RISK-DEV-001", "false_positive")
    assert rv.false_positive_rate() == 0.5

