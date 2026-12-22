"""Benchmark data models and registry."""

from typing import List, Optional
from pydantic import BaseModel

BENCHMARK_CATEGORIES = {
    "historical",
    "internal",
    "location",
    "industry",
    "competitor",
}


class Benchmark(BaseModel):
    metric_name: str
    value: float
    unit: str
    category: str = "internal"  # historical | internal | location | industry | competitor
    location: Optional[str] = None
    property_type: Optional[str] = None
    source: str
    period: str
    publication_date: Optional[str] = None
    confidence: Optional[float] = None
    methodology: Optional[str] = None
    sample_size: Optional[int] = None
    segment: Optional[str] = None
    source_reliability: float = 0.8  # 0.0 to 1.0
    price_basis: str = "transaction"  # transaction | asking
    project_stage: Optional[str] = None


class BenchmarkRegistry:
    """Stores user-provided and approved internal benchmarks."""

    def __init__(self) -> None:
        self._benchmarks: List[Benchmark] = []

    def add(self, benchmark: Benchmark) -> None:
        if benchmark.category not in BENCHMARK_CATEGORIES:
            raise ValueError(f"Unsupported benchmark category: {benchmark.category}")
        self._benchmarks.append(benchmark)

    def list_all(self) -> List[Benchmark]:
        return list(self._benchmarks)

