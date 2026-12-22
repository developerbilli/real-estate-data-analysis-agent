"""Adversarial tests for Phase 9 Self-Correction & Independent Verification."""

from verification.correction_agent import CorrectionAgent
from verification.retry_manager import RetryManager
from verification.verifier import IndependentVerifier


def test_verifier_rejects_wrong_avg_price_and_contradiction():
    units = [
        {"unit_id": "U1", "price": 6_000_000},
        {"unit_id": "U1", "price": 6_000_000},  # duplicate
        {"unit_id": "U2", "price": 8_000_000},
    ]
    verifier = IndependentVerifier()
    res = verifier.verify(
        unit_rows=units,
        reported_metrics={"avg_price": 7_500_000.0, "mom_price_change_pct": 5.0},
        insight_texts=["Property prices are declining across the locality."],
    )
    assert res.passed is False
    assert res.status == "CORRECTION_REQUIRED"
    assert "incorrect_formula" in res.failed_checks
    assert "unsupported_explanation" in res.failed_checks


def test_correction_routing_and_bounded_retries():
    units = [
        {"unit_id": "U1", "price": 6_000_000},
        {"unit_id": "U2", "price": 8_000_000},
    ]
    router = CorrectionAgent()
    routes = router.route_failures(["incorrect_formula", "invalid_benchmark"])
    assert routes["incorrect_formula"] == "Metrics engine"
    assert routes["invalid_benchmark"] == "Benchmark engine"

    # Successful self-correction on retry 1
    rm = RetryManager(max_retries=2)
    out = rm.run_with_retries(
        unit_rows=units,
        initial_metrics={"avg_price": 9_999_999.0},
        insight_texts=[],
        corrector_fn=lambda m, checks, r: {"avg_price": 7_000_000.0},
    )
    assert out["verification"].passed is True
    assert out["verification"].status == "VERIFIED"
    assert out["verification"].retry_count == 1

    # Exhausted retries escalate to NEEDS_HUMAN_REVIEW
    out_fail = rm.run_with_retries(
        unit_rows=units,
        initial_metrics={"avg_price": 9_999_999.0},
        insight_texts=[],
        corrector_fn=lambda m, checks, r: m,  # fails to fix
    )
    assert out_fail["verification"].passed is False
    assert out_fail["verification"].status == "NEEDS_HUMAN_REVIEW"

