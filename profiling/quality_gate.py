"""Pre-analysis Data-Quality Gate: blocks, quarantines, or flags issues before analysis."""

from typing import List
from pydantic import BaseModel, Field


class GateDecision(BaseModel):
    status: str  # PASS | PASS_WITH_WARNINGS | NEEDS_HUMAN_REVIEW | BLOCKED
    blocking_reasons: List[str] = Field(default_factory=list)
    quarantined_ids: List[str] = Field(default_factory=list)
    review_reasons: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


class DataQualityGate:
    """Enforces data-quality gates between ingestion and analytical execution."""

    def evaluate(
        self,
        missing_columns: List[str],
        orphan_ids: List[str],
        missing_value_pct: float = 0.0,
        outlier_count: int = 0,
        uncertain_normalizations: int = 0,
        quarantine_orphans: bool = False,
    ) -> GateDecision:
        blocking: List[str] = []
        quarantined: List[str] = []
        review: List[str] = []
        warnings: List[str] = []

        if missing_columns:
            blocking.append(f"Critical schema failure: missing columns {missing_columns}.")

        if orphan_ids:
            if quarantine_orphans:
                quarantined.extend(orphan_ids)
                warnings.append(f"Quarantined {len(orphan_ids)} orphan record(s) with broken foreign keys.")
            else:
                blocking.append(f"Broken foreign keys: {len(orphan_ids)} orphan record(s) found.")

        if blocking:
            return GateDecision(status="BLOCKED", blocking_reasons=blocking, warnings=warnings)

        if outlier_count > 0:
            review.append(f"{outlier_count} suspicious statistical outlier(s) flagged for review.")
        if uncertain_normalizations > 0:
            review.append(f"{uncertain_normalizations} uncertain normalization(s) require human approval.")

        if review:
            return GateDecision(
                status="NEEDS_HUMAN_REVIEW",
                quarantined_ids=quarantined,
                review_reasons=review,
                warnings=warnings,
            )

        if missing_value_pct > 0:
            warnings.append(f"Minor missing values detected ({missing_value_pct:.1f}%).")
            return GateDecision(status="PASS_WITH_WARNINGS", quarantined_ids=quarantined, warnings=warnings)

        return GateDecision(status="PASS", quarantined_ids=quarantined, warnings=warnings)

