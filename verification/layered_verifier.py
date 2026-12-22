"""5-Layer Independent Verification: Data, Calculation, Analytical, Insight, Permission."""

from typing import Any, Dict, List, Optional, Set
from pydantic import BaseModel, Field

from .verification_rules import check_insight_contradiction, recalculate_avg_price


class LayeredVerificationResult(BaseModel):
    passed: bool
    status: str  # VERIFIED | CORRECTION_REQUIRED | NEEDS_HUMAN_REVIEW | BLOCKED
    failed_layers: List[str] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)


class LayeredVerifier:
    """Executes all 5 independent verification layers."""

    def verify_all(
        self,
        unit_rows: List[Dict[str, Any]],
        reported_metrics: Dict[str, float],
        valid_project_ids: Set[str],
        insight_texts: Optional[List[str]] = None,
        benchmark_tier: Optional[str] = None,
        approval_required: bool = False,
        approval_status: str = "not_required",
    ) -> LayeredVerificationResult:
        failed_layers: List[str] = []
        issues: List[str] = []

        # Layer 1 — Data verification (foreign keys)
        orphans = [u.get("unit_id") for u in unit_rows if u.get("project_id") not in valid_project_ids]
        if orphans:
            failed_layers.append("Layer 1: Data")
            issues.append(f"Orphan unit(s) detected: {orphans}")

        # Layer 2 — Calculation verification (independent recalculation)
        if "avg_price" in reported_metrics:
            recalc = recalculate_avg_price(unit_rows)
            if recalc is None or abs(recalc - reported_metrics["avg_price"]) > 1e-2:
                failed_layers.append("Layer 2: Calculation")
                issues.append(f"avg_price mismatch: reported {reported_metrics['avg_price']}, recalc {recalc}")

        # Layer 3 — Analytical verification (benchmark governance)
        if benchmark_tier in ("Low", "Rejected"):
            failed_layers.append("Layer 3: Analytical")
            issues.append(f"Benchmark confidence tier '{benchmark_tier}' is insufficient.")

        # Layer 4 — Insight verification (contradictions)
        for text in insight_texts or []:
            contradictions = check_insight_contradiction(reported_metrics, text)
            if contradictions:
                failed_layers.append("Layer 4: Insight")
                issues.extend(contradictions)

        # Layer 5 — Permission verification
        if approval_required and approval_status != "approved":
            failed_layers.append("Layer 5: Permission")
            issues.append(f"Required approval not granted (status='{approval_status}').")

        passed = len(failed_layers) == 0
        status = "VERIFIED" if passed else ("BLOCKED" if "Layer 5: Permission" in failed_layers else "CORRECTION_REQUIRED")
        return LayeredVerificationResult(
            passed=passed,
            status=status,
            failed_layers=failed_layers,
            issues=issues,
        )

