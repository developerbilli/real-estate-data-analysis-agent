"""Unit and integration tests for the Real Estate Market Intelligence Agent."""

from pathlib import Path

from agents.data_profiling import DataProfilingAgent
from agents.orchestrator import RealEstateOrchestrator

DATASET_PATH = Path(__file__).resolve().parent.parent / "data" / "real_estate_inventory.csv"


def test_data_profiling_detects_anomalies():
    profiler = DataProfilingAgent()
    report = profiler.profile_csv(DATASET_PATH)

    assert report.total_rows == 1250
    anomaly_types = {a.anomaly_type for a in report.anomalies}
    assert "invalid_inventory" in anomaly_types
    assert "missing_price" in anomaly_types
    assert "duplicate_project_id" in anomaly_types

    # The invalid_inventory row (500 > 400) must be flagged for human review, not silently corrected
    human_review = [a for a in report.anomalies if a.requires_human_review]
    assert any(a.anomaly_type == "invalid_inventory" for a in human_review)
    assert len(report.clean_records) == 1249


def test_orchestrator_inventory_question():
    orch = RealEstateOrchestrator()
    report = orch.answer_question(
        DATASET_PATH,
        "How many residential and commercial projects are currently available?",
    )
    assert report.verification.passed is True
    assert report.metrics["total_projects"] == 1249
    assert report.metrics["residential_projects"] + report.metrics["commercial_projects"] == 1249


def test_orchestrator_pricing_and_segmentation():
    orch = RealEstateOrchestrator()
    report = orch.answer_question(
        DATASET_PATH,
        "Show me properties available under ₹50 lakh.",
    )
    assert report.verification.passed is True
    assert "price_segments" in report.metrics
    assert report.metrics["areas_covered"] == 18


def test_orchestrator_launch_recommendation():
    orch = RealEstateOrchestrator()
    report = orch.answer_question(
        DATASET_PATH,
        "Which area should we focus on if we want to launch a new residential project?",
    )
    assert report.verification.passed is True
    assert len(report.metrics["launch_shortlist"]) == 3
    assert any("construction costs" in rec.lower() for rec in report.recommendations)
    assert len(report.risks) > 0

