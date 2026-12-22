"""Independent Verifier with safe failure states."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from .verification_rules import check_insight_contradiction, recalculate_avg_price

SAFE_STATES = {
    "VERIFIED",
    "CORRECTION_REQUIRED",
    "NEEDS_HUMAN_REVIEW",
    "BLOCKED",
    "FAILED",
}


class VerificationResult(BaseModel):
    passed: bool
    status: str  # VERIFIED | CORRECTION_REQUIRED | NEEDS_HUMAN_REVIEW | BLOCKED | FAILED
    failed_checks: List[str] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)
    correction_required: bool = False
    retry_count: int = 0


class IndependentVerifier:
    """Validates metrics, benchmarks, and insights without trusting upstream claims."""

    def verify(
        self,
        unit_rows: List[Dict[str, Any]],
        reported_metrics: Dict[str, float],
        insight_texts: Optional[List[str]] = None,
        retry_count: int = 0,
        tolerance: float = 1e-2,
    ) -> VerificationResult:
        failed_checks: List[str] = []
        issues: List[str] = []

        if "avg_price" in reported_metrics:
            recalc = recalculate_avg_price(unit_rows)
            rep = reported_metrics["avg_price"]
            if recalc is None or abs(recalc - rep) > tolerance:
                failed_checks.append("incorrect_formula")
                issues.append(f"avg_price mismatch: reported {rep}, recalculated {recalc}.")

        for text in insight_texts or []:
            contradictions = check_insight_contradiction(reported_metrics, text)
            if contradictions:
                failed_checks.append("unsupported_explanation")
                issues.extend(contradictions)

        passed = len(failed_checks) == 0
        status = "VERIFIED" if passed else "CORRECTION_REQUIRED"
        return VerificationResult(
            passed=passed,
            status=status,
            failed_checks=failed_checks,
            issues=issues,
            correction_required=not passed,
            retry_count=retry_count,
        )

