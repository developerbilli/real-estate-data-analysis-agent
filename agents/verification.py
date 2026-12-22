"""Independent Verification Agent: validates calculations, totals, and filters."""

from typing import Any, Dict, List

from .models import ProjectRecord, VerificationResult


class VerificationAgent:
    """Independently cross-checks computed metrics against raw clean records."""

    def verify(self, records: List[ProjectRecord], metrics: Dict[str, Any]) -> VerificationResult:
        checks_run: List[str] = []
        discrepancies: List[str] = []

        if "total_projects" in metrics:
            checks_run.append("total_projects_count")
            if metrics["total_projects"] != len(records):
                discrepancies.append(
                    f"total_projects mismatch: reported {metrics['total_projects']}, actual {len(records)}"
                )

        if "residential_projects" in metrics and "commercial_projects" in metrics:
            checks_run.append("property_type_split_sum")
            res = sum(1 for r in records if r.property_type == "Residential")
            com = sum(1 for r in records if r.property_type == "Commercial")
            if metrics["residential_projects"] != res or metrics["commercial_projects"] != com:
                discrepancies.append(
                    f"Property type split mismatch: reported ({metrics['residential_projects']}, "
                    f"{metrics['commercial_projects']}), actual ({res}, {com})"
                )

        if "total_available_units" in metrics:
            checks_run.append("available_units_sum")
            actual_avail = sum(r.available_units for r in records)
            if metrics["total_available_units"] != actual_avail:
                discrepancies.append(
                    f"total_available_units mismatch: reported {metrics['total_available_units']}, "
                    f"actual {actual_avail}"
                )

        if "price_segments" in metrics:
            checks_run.append("price_segmentation_non_negative")
            for seg, count in metrics["price_segments"].items():
                if count < 0:
                    discrepancies.append(f"Negative count in price segment {seg}: {count}")

        return VerificationResult(
            passed=len(discrepancies) == 0,
            checks_run=checks_run,
            discrepancies=discrepancies,
        )

