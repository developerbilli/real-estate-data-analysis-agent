"""Benchmark source governance, freshness monitoring, and 4-tier confidence assessment."""

from datetime import date, datetime
from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

FRESHNESS_POLICIES_DAYS: Dict[str, int] = {
    "verified_transaction": 180,
    "approved_internal": 120,
    "licensed_provider": 90,
    "scraped_listing": 30,
}


class BenchmarkRecord(BaseModel):
    benchmark_id: str
    source_name: str
    source_url: Optional[str] = None
    source_type: Literal[
        "approved_internal",
        "verified_transaction",
        "licensed_provider",
        "scraped_listing",
    ] = "approved_internal"
    locality: str
    property_type: str
    price_basis: Literal["transaction", "asking"] = "transaction"
    period_start: date
    period_end: date
    sample_size: int
    collected_at: datetime
    confidence: Optional[float] = None


class GovernanceEvaluation(BaseModel):
    tier: Literal["High", "Medium", "Low", "Rejected"]
    stale: bool
    allow_confident_recommendation: bool
    reasons: List[str] = Field(default_factory=list)


def evaluate_benchmark_governance(
    record: BenchmarkRecord,
    actual_price_basis: str = "transaction",
    as_of_date: Optional[date] = None,
) -> GovernanceEvaluation:
    ref_date = as_of_date or date.today()
    reasons: List[str] = []

    if record.period_end < record.period_start or record.sample_size <= 0:
        return GovernanceEvaluation(
            tier="Rejected",
            stale=True,
            allow_confident_recommendation=False,
            reasons=["Invalid period range or non-positive sample_size."],
        )

    if record.source_type == "scraped_listing" and actual_price_basis == "transaction":
        return GovernanceEvaluation(
            tier="Rejected",
            stale=False,
            allow_confident_recommendation=False,
            reasons=["Scraped listings cannot be treated as verified transaction benchmarks."],
        )

    max_age_days = FRESHNESS_POLICIES_DAYS[record.source_type]
    age_days = (ref_date - record.period_end).days
    stale = age_days > max_age_days
    if stale:
        reasons.append(f"Stale benchmark: {age_days} days old (limit {max_age_days} days for {record.source_type}).")

    if record.sample_size < 10:
        reasons.append(f"Small sample size ({record.sample_size} < 10).")

    if stale or record.sample_size < 10:
        tier: Literal["High", "Medium", "Low", "Rejected"] = "Low" if (stale and record.sample_size < 10) else "Medium"
        if stale and record.source_type == "scraped_listing":
            tier = "Low"
    else:
        tier = "High"

    return GovernanceEvaluation(
        tier=tier,
        stale=stale,
        allow_confident_recommendation=tier in ("High", "Medium"),
        reasons=reasons,
    )

