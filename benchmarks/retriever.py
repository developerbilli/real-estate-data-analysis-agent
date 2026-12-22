"""Benchmark retrieval from user-provided and approved internal sources."""

from typing import List, Optional

from .benchmark_registry import Benchmark, BenchmarkRegistry


class BenchmarkRetriever:
    """Retrieves matching benchmarks; never fabricates missing benchmarks."""

    def __init__(self, registry: BenchmarkRegistry) -> None:
        self.registry = registry

    def retrieve(
        self,
        metric_name: str,
        location: Optional[str] = None,
        property_type: Optional[str] = None,
        category: Optional[str] = None,
    ) -> List[Benchmark]:
        results = []
        for b in self.registry.list_all():
            if b.metric_name != metric_name:
                continue
            if location and b.location and b.location.lower() != location.lower():
                continue
            if property_type and b.property_type and b.property_type.lower() != property_type.lower():
                continue
            if category and b.category != category:
                continue
            results.append(b)
        return results

