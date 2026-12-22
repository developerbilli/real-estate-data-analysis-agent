"""Validates AnalysisPlan against registered datasets, columns, metrics, and benchmarks."""

from typing import Dict, List, Set

from .schemas import AnalysisPlan, PlanValidationResult

SUPPORTED_METRICS: Set[str] = {
    "project_count",
    "unit_count",
    "available_units",
    "sold_units",
    "avg_price",
    "median_price",
    "avg_price_per_sqft",
    "absorption_rate",
    "unsold_ratio",
}


class PlanValidator:
    """Rejects invalid or unsupported AnalysisPlans before execution."""

    def validate(
        self,
        plan: AnalysisPlan,
        available_datasets: Dict[str, Set[str]],
        dataset_row_counts: Dict[str, int],
        available_benchmarks: Set[str] = frozenset(),
        min_records: int = 1,
    ) -> PlanValidationResult:
        errors: List[str] = []

        for ds in plan.datasets:
            if ds not in available_datasets:
                errors.append(f"Requested dataset '{ds}' does not exist.")
            elif dataset_row_counts.get(ds, 0) < min_records:
                errors.append(f"Dataset '{ds}' has fewer than {min_records} records.")

        all_cols: Set[str] = set()
        for ds in plan.datasets:
            all_cols.update(available_datasets.get(ds, set()))

        for col in plan.group_by:
            if col not in all_cols:
                errors.append(f"Requested group_by column '{col}' does not exist.")

        for m in plan.metrics:
            if m not in SUPPORTED_METRICS:
                errors.append(f"Unsupported metric '{m}'.")

        for b in plan.benchmark_requirements:
            if b not in available_benchmarks:
                errors.append(f"Requested benchmark '{b}' is not available.")

        date_range = plan.filters.get("date_range")
        if date_range and len(date_range) == 2 and date_range[0] > date_range[1]:
            errors.append(f"Invalid date range: {date_range[0]} > {date_range[1]}.")

        return PlanValidationResult(valid=len(errors) == 0, errors=errors)

