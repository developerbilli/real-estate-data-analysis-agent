"""Benchmark comparison engine with honest missing-benchmark handling."""

from dataclasses import dataclass, field
from typing import List, Optional

from .benchmark_confidence import assess_benchmark_confidence
from .benchmark_registry import Benchmark
from .source_validator import SourceValidator


@dataclass
class ComparisonResult:
    status: str  # compared | missing_benchmark | incomparable
    actual_value: float
    benchmark_value: Optional[float] = None
    difference_pct: Optional[float] = None
    confidence_tier: Optional[str] = None
    explanation: str = ""
    warnings: List[str] = field(default_factory=list)


class BenchmarkComparator:
    """Compares actual metrics against validated benchmarks."""

    def __init__(self) -> None:
        self.validator = SourceValidator()

    def compare(
        self,
        actual_value: float,
        actual_unit: str,
        benchmark: Optional[Benchmark],
        actual_location: Optional[str] = None,
        actual_property_type: Optional[str] = None,
        actual_price_basis: str = "transaction",
    ) -> ComparisonResult:
        if benchmark is None:
            return ComparisonResult(
                status="missing_benchmark",
                actual_value=actual_value,
                explanation=(
                    "No reliable benchmark is available. Consider using historical or internal "
                    "targets, or provide a benchmark value. No market average was fabricated."
                ),
            )

        comp = self.validator.validate_comparability(
            benchmark=benchmark,
            actual_unit=actual_unit,
            actual_location=actual_location,
            actual_property_type=actual_property_type,
            actual_price_basis=actual_price_basis,
        )

        if not comp.comparable:
            return ComparisonResult(
                status="incomparable",
                actual_value=actual_value,
                benchmark_value=benchmark.value,
                explanation="Benchmark rejected due to comparability mismatch.",
                warnings=comp.reasons,
            )

        if benchmark.value == 0:
            return ComparisonResult(
                status="incomparable",
                actual_value=actual_value,
                explanation="Benchmark value is 0; percentage difference cannot be computed.",
            )

        diff_pct = round(((actual_value - benchmark.value) / benchmark.value) * 100.0, 2)
        conf = assess_benchmark_confidence(benchmark, stale=comp.stale)

        return ComparisonResult(
            status="compared",
            actual_value=actual_value,
            benchmark_value=benchmark.value,
            difference_pct=diff_pct,
            confidence_tier=conf.tier,
            explanation=(
                f"Actual ({actual_value:,.2f} {actual_unit}) is {diff_pct:+.1f}% vs "
                f"benchmark ({benchmark.value:,.2f} {benchmark.unit}) from {benchmark.source} "
                f"[{conf.tier} confidence]."
            ),
            warnings=comp.reasons,
        )

