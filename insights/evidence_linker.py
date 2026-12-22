"""Evidence linking and validation for insights."""

from typing import List, Set
from pydantic import BaseModel, Field

INSIGHT_CATEGORIES = {
    "Positive performance",
    "Negative performance",
    "Emerging trends",
    "Market opportunities",
    "Operational concerns",
    "Data limitations",
}


class EvidenceRef(BaseModel):
    metric_ids: List[str] = Field(default_factory=list)
    risk_ids: List[str] = Field(default_factory=list)
    benchmark_ids: List[str] = Field(default_factory=list)
    dataset_ids: List[str] = Field(default_factory=list)
    date_ranges: List[str] = Field(default_factory=list)


class LinkedInsight(BaseModel):
    insight_id: str
    category: str
    summary: str
    evidence: EvidenceRef
    assumptions: List[str] = Field(default_factory=list)
    confidence: str = "medium"  # high | medium | low
    missing_information: List[str] = Field(default_factory=list)
    alternative_explanations: List[str] = Field(default_factory=list)


def validate_evidence_links(
    insight: LinkedInsight,
    valid_metric_ids: Set[str],
    valid_risk_ids: Set[str],
) -> List[str]:
    """Ensure no insight references nonexistent metrics or risks."""
    errors: List[str] = []
    for mid in insight.evidence.metric_ids:
        if mid not in valid_metric_ids:
            errors.append(f"Insight '{insight.insight_id}' references nonexistent metric '{mid}'.")
    for rid in insight.evidence.risk_ids:
        if rid not in valid_risk_ids:
            errors.append(f"Insight '{insight.insight_id}' references nonexistent risk '{rid}'.")
    return errors

