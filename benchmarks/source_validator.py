"""Comparability and staleness validation for benchmarks."""

from dataclasses import dataclass, field
from typing import List, Optional

from .benchmark_registry import Benchmark


@dataclass
class ComparabilityResult:
    comparable: bool
    stale: bool
    reasons: List[str] = field(default_factory=list)


class SourceValidator:
    """Validates that a benchmark is comparable and not stale."""

    def validate_comparability(
        self,
        benchmark: Benchmark,
        actual_unit: str,
        actual_location: Optional[str] = None,
        actual_property_type: Optional[str] = None,
        actual_period: Optional[str] = None,
        actual_price_basis: str = "transaction",
        actual_project_stage: Optional[str] = None,
        actual_area_type: Optional[str] = None,
        actual_segment: Optional[str] = None,
        min_sample_size: int = 10,
        current_year: int = 2026,
    ) -> ComparabilityResult:
        reasons: List[str] = []

        if benchmark.unit != actual_unit:
            reasons.append(f"Unit mismatch: benchmark '{benchmark.unit}' vs actual '{actual_unit}'.")

        if actual_property_type:
            if not benchmark.property_type or benchmark.property_type.lower() != actual_property_type.lower():
                reasons.append(
                    f"Property type mismatch or missing: benchmark '{benchmark.property_type}' vs actual '{actual_property_type}'."
                )

        if actual_location:
            if not benchmark.location or benchmark.location.lower() != actual_location.lower():
                reasons.append(
                    f"Location mismatch or missing: benchmark '{benchmark.location}' vs actual '{actual_location}'."
                )

        if benchmark.price_basis != actual_price_basis:
            reasons.append(
                f"Price basis mismatch: benchmark '{benchmark.price_basis}' vs actual '{actual_price_basis}'."
            )

        if actual_project_stage and benchmark.project_stage:
            if benchmark.project_stage.lower() != actual_project_stage.lower():
                reasons.append(
                    f"Project stage mismatch: benchmark '{benchmark.project_stage}' vs actual '{actual_project_stage}'."
                )

        if actual_segment and benchmark.segment:
            if benchmark.segment.lower() != actual_segment.lower():
                reasons.append(
                    f"Segment mismatch: benchmark '{benchmark.segment}' vs actual '{actual_segment}'."
                )

        if benchmark.sample_size is not None and benchmark.sample_size < min_sample_size:
            reasons.append(
                f"Insufficient sample size: {benchmark.sample_size} < {min_sample_size}."
            )

        stale = False
        if benchmark.publication_date and len(benchmark.publication_date) >= 4:
            try:
                pub_year = int(benchmark.publication_date[:4])
                if current_year - pub_year >= 2:
                    stale = True
                    reasons.append(f"Benchmark is stale (published {benchmark.publication_date}).")
            except ValueError:
                pass

        comparable = not any("mismatch" in r.lower() for r in reasons)
        return ComparabilityResult(comparable=comparable, stale=stale, reasons=reasons)

