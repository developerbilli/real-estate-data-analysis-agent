"""Stage 3: Analytical correctness, independent verification, and edge-case tests."""

from datetime import datetime, timedelta, timezone
import json
import pytest

from benchmarks.benchmark_registry import Benchmark
from benchmarks.source_validator import SourceValidator
from insights.llm_guard import LLMOutputRejectedError, parse_and_validate_llm_insight
from metrics.calculator import MetricCalculator
from risk.risk_scoring import RiskScorer


def test_independent_metric_calculations_match_expected():
    units = [
        {"unit_id": "U1", "project_id": "P1", "availability_status": "Available", "price": 4_000_000, "area_sqft": 1000, "locality": "A"},
        {"unit_id": "U2", "project_id": "P1", "availability_status": "Sold", "price": 6_000_000, "area_sqft": 1200, "locality": "A"},
        {"unit_id": "U3", "project_id": "P1", "availability_status": "Reserved", "price": 5_000_000, "area_sqft": 1000, "locality": "A"},
        {"unit_id": "U4", "project_id": "P1", "availability_status": "Blocked", "price": 8_000_000, "area_sqft": 1600, "locality": "A"},
    ]
    calc = MetricCalculator()
    expected = {
        "total_units": 4,
        "available_units": 1,
        "sold_units": 1,
        "unsold_units": 2,
        "avg_price": 5_750_000.0,
        "median_price": 5_500_000.0,
        "min_price": 4_000_000.0,
        "max_price": 8_000_000.0,
        "avg_price_per_sqft": 4750.0,
    }
    for metric_name, exp_val in expected.items():
        res = calc.compute_metric(metric_name, dataset_id="ds_stage3", unit_rows=units)
        assert res.status == "ok"
        assert res.value == pytest.approx(exp_val, rel=1e-3), f"Mismatch for {metric_name}"


def test_benchmark_comparability_and_sample_size_rules():
    validator = SourceValidator()
    now = datetime.now(timezone.utc)
    rec = Benchmark(
        benchmark_id="BM-1",
        metric_name="avg_price_per_sqft",
        value=5000.0,
        unit="INR",
        source="Internal",
        location="Satellite",
        property_type="Residential",
        price_basis="transaction",
        period=now.strftime("%Y-%m"),
        sample_size=25,
        timestamp=now,
    )
    ok_res = validator.validate_comparability(
        rec,
        actual_unit="INR",
        actual_location="Satellite",
        actual_property_type="Residential",
        actual_price_basis="transaction",
    )
    assert ok_res.comparable is True
    assert ok_res.stale is False

    mismatch_res = validator.validate_comparability(rec, actual_unit="INR", actual_location="Bopal")
    assert mismatch_res.comparable is False


def test_llm_numerical_claim_validation_rejects_unsupported_numbers():
    raw_bad = json.dumps({
        "title": "Price Surge",
        "explanation": "Average price jumped to 9900000 INR.",
        "metric_ids": ["avg_price"],
        "risk_ids": [],
        "confidence": 0.9,
        "limitations": [],
    })
    with pytest.raises(LLMOutputRejectedError, match="Unsupported numerical claim"):
        parse_and_validate_llm_insight(
            raw_bad,
            valid_metric_ids={"avg_price"},
            valid_risk_ids=set(),
            metric_values={"avg_price": 5_000_000.0},
        )

    raw_good = json.dumps({
        "title": "Price Summary",
        "explanation": "Average price is 5000000 INR.",
        "metric_ids": ["avg_price"],
        "risk_ids": [],
        "confidence": 0.9,
        "limitations": [],
    })
    out = parse_and_validate_llm_insight(
        raw_good,
        valid_metric_ids={"avg_price"},
        valid_risk_ids=set(),
        metric_values={"avg_price": 5_000_000.0},
    )
    assert out.title == "Price Summary"


def test_risk_scoring_flags_high_unsold_concentration():
    units = [
        {"unit_id": f"U{i}", "project_id": "P1", "availability_status": "Available", "price": 5_000_000, "area_sqft": 1000, "locality": "ZoneX"}
        for i in range(10)
    ]
    scorer = RiskScorer()
    risks = scorer.evaluate_location_risks(units, units)
    assert len(risks) >= 1
    assert any("ZoneX" in r.risk_name for r in risks)
