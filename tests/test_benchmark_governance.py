"""Tests for Benchmark Source Governance, Freshness, and Confidence Tiers."""

from datetime import date, datetime, timezone

from benchmarks.governance import BenchmarkRecord, evaluate_benchmark_governance


def test_benchmark_governance_tiers_and_freshness():
    as_of = date(2026, 12, 22)

    high_rec = BenchmarkRecord(
        benchmark_id="BM-1",
        source_name="RERA Verified Registry",
        locality="Satellite",
        property_type="Residential",
        price_basis="transaction",
        source_type="verified_transaction",
        period_start=date(2026, 7, 1),
        period_end=date(2026, 9, 30),
        sample_size=45,
        collected_at=datetime(2026, 10, 5, tzinfo=timezone.utc),
    )
    ev_high = evaluate_benchmark_governance(high_rec, as_of_date=as_of)
    assert ev_high.tier == "High"
    assert ev_high.stale is False
    assert ev_high.allow_confident_recommendation is True

    scraped_rec = high_rec.model_copy(update={"benchmark_id": "BM-2", "source_type": "scraped_listing"})
    ev_rej = evaluate_benchmark_governance(scraped_rec, actual_price_basis="transaction", as_of_date=as_of)
    assert ev_rej.tier == "Rejected"
    assert ev_rej.allow_confident_recommendation is False

    stale_small = high_rec.model_copy(
        update={"benchmark_id": "BM-3", "period_start": date(2024, 10, 1), "period_end": date(2025, 1, 1), "sample_size": 5}
    )
    ev_low = evaluate_benchmark_governance(stale_small, as_of_date=as_of)
    assert ev_low.tier == "Low"
    assert ev_low.stale is True
    assert ev_low.allow_confident_recommendation is False
