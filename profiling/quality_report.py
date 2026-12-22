"""Explainable data-quality scoring and cleaning recommendations."""

from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, List

from .profiler import ColumnProfile
from .validator import ValidationIssue


@dataclass
class QualityScoreBreakdown:
    completeness: float
    validity: float
    uniqueness: float
    referential_integrity: float
    consistency: float
    explanations: List[str] = field(default_factory=list)


@dataclass
class CleaningRecommendation:
    rec_id: str
    rule: str
    affected_count: int
    description: str
    proposed_action: str
    material: bool = True


def build_quality_report(
    total_rows: int,
    profiles: List[ColumnProfile],
    issues: List[ValidationIssue],
) -> tuple:
    """Compute explainable 5-dimension quality scores and cleaning recommendations."""
    if total_rows == 0:
        return QualityScoreBreakdown(0, 0, 0, 0, 0, ["Dataset is empty."]), []

    avg_missing = sum(p.missing_pct for p in profiles) / len(profiles) if profiles else 0.0
    completeness = round(max(0.0, 100.0 - avg_missing), 2)

    rule_counts = Counter(i.rule for i in issues)
    validity_errors = sum(
        rule_counts[r] for r in ("invalid_price", "invalid_area", "invalid_property_type", "invalid_availability_status")
    )
    uniqueness_errors = sum(rule_counts[r] for r in ("duplicate_project_id", "duplicate_unit_id"))
    ref_errors = rule_counts["orphan_unit"]
    consistency_errors = rule_counts["invalid_date"]

    def _pct(err_count: int) -> float:
        return round(max(0.0, 100.0 - (err_count / total_rows) * 100.0), 2)

    explanations = []
    for rule, count in rule_counts.items():
        explanations.append(f"{count} record(s) failed '{rule}'.")

    score = QualityScoreBreakdown(
        completeness=completeness,
        validity=_pct(validity_errors),
        uniqueness=_pct(uniqueness_errors),
        referential_integrity=_pct(ref_errors),
        consistency=_pct(consistency_errors),
        explanations=explanations,
    )

    recommendations = []
    for idx, (rule, count) in enumerate(rule_counts.items(), start=1):
        recommendations.append(
            CleaningRecommendation(
                rec_id=f"REC-{idx:03d}",
                rule=rule,
                affected_count=count,
                description=f"{count} record(s) triggered '{rule}'.",
                proposed_action=f"Exclude or repair {count} record(s) with '{rule}' after human review.",
                material=True,
            )
        )

    return score, recommendations

