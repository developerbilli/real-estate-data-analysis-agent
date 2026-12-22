"""Tests for Phase 6 Benchmark Intelligence Engine."""

from benchmarks.benchmark_registry import Benchmark, BenchmarkRegistry
from benchmarks.comparator import BenchmarkComparator
from benchmarks.retriever import BenchmarkRetriever


def test_benchmark_comparison_and_staleness():
    reg = BenchmarkRegistry()
    b_fresh = Benchmark(
        metric_name="avg_price_per_sqft",
        value=7500.0,
        unit="INR/sqft",
        category="location",
        location="Area A",
        property_type="Residential",
        source="Internal Q3 Report",
        period="2026-Q3",
        publication_date="2026-09-01",
        sample_size=50,
        source_reliability=0.9,
    )
    reg.add(b_fresh)

    retriever = BenchmarkRetriever(reg)
    found = retriever.retrieve("avg_price_per_sqft", location="Area A", property_type="Residential")
    assert len(found) == 1

    comp = BenchmarkComparator()
    res = comp.compare(
        actual_value=8500.0,
        actual_unit="INR/sqft",
        benchmark=found[0],
        actual_location="Area A",
        actual_property_type="Residential",
    )
    assert res.status == "compared"
    assert res.difference_pct == 13.33
    assert res.confidence_tier == "high"


def test_incomparable_and_missing_benchmarks():
    comp = BenchmarkComparator()

    # Missing benchmark
    missing_res = comp.compare(actual_value=7000.0, actual_unit="INR/sqft", benchmark=None)
    assert missing_res.status == "missing_benchmark"
    assert "fabricated" in missing_res.explanation.lower()

    # Incomparable (asking vs transaction)
    b_asking = Benchmark(
        metric_name="avg_price_per_sqft",
        value=8000.0,
        unit="INR/sqft",
        category="industry",
        location="Area A",
        property_type="Residential",
        source="Portal Listing",
        period="2026-Q3",
        price_basis="asking",
    )
    incomp_res = comp.compare(
        actual_value=7000.0,
        actual_unit="INR/sqft",
        benchmark=b_asking,
        actual_location="Area A",
        actual_property_type="Residential",
        actual_price_basis="transaction",
    )
    assert incomp_res.status == "incomparable"

