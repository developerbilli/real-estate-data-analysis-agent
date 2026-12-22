"""Benchmark confidence assessment."""

from dataclasses import dataclass
from typing import Optional

from .benchmark_registry import Benchmark


@dataclass
class ConfidenceAssessment:
    score: float  # 0.0 to 1.0
    tier: str     # high | medium | low


def assess_benchmark_confidence(
    benchmark: Benchmark,
    stale: bool,
    location_match: bool = True,
    metric_compatible: bool = True,
) -> ConfidenceAssessment:
    score = benchmark.source_reliability
    if stale:
        score -= 0.25
    if not location_match:
        score -= 0.20
    if not metric_compatible:
        score -= 0.30
    if benchmark.sample_size is not None and benchmark.sample_size < 10:
        score -= 0.15

    score = round(max(0.0, min(1.0, score)), 2)
    tier = "high" if score >= 0.75 else ("medium" if score >= 0.5 else "low")
    return ConfidenceAssessment(score=score, tier=tier)

