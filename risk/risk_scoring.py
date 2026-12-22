"""Rule-based, location-wise, and developer-wise risk scoring."""

from collections import defaultdict
from datetime import date
from typing import Any, Dict, List, Optional

from .risk_taxonomy import RiskResult, RiskThresholds


class RiskScorer:
    """Evaluates inventory, pricing, location, and developer risks with explicit evidence."""

    def __init__(self, thresholds: Optional[RiskThresholds] = None) -> None:
        self.thresholds = thresholds or RiskThresholds()

    def evaluate_location_risks(
        self,
        unit_rows: List[Dict[str, Any]],
        project_rows: List[Dict[str, Any]],
    ) -> List[RiskResult]:
        proj_loc = {str(p.get("project_id", "")): str(p.get("locality", "Unknown")) for p in project_rows}
        loc_counts: Dict[str, Dict[str, int]] = defaultdict(lambda: {"total": 0, "unsold": 0})

        for u in unit_rows:
            loc = proj_loc.get(str(u.get("project_id", "")), "Unknown")
            status = str(u.get("availability_status", "")).strip().lower()
            loc_counts[loc]["total"] += 1
            if status in ("available", "reserved"):
                loc_counts[loc]["unsold"] += 1

        total_unsold_all = sum(v["unsold"] for v in loc_counts.values())
        risks: List[RiskResult] = []
        idx = 1

        for loc, counts in loc_counts.items():
            if counts["total"] == 0:
                continue
            unsold_ratio = counts["unsold"] / counts["total"]
            if unsold_ratio > self.thresholds.unsold_inventory_ratio:
                risks.append(
                    RiskResult(
                        risk_id=f"RISK-LOC-{idx:03d}",
                        risk_name=f"High unsold inventory in {loc}",
                        category="Location risk",
                        severity="high",
                        evidence=[
                            f"{counts['unsold']} of {counts['total']} units unsold ({unsold_ratio:.1%}).",
                            f"Exceeds threshold ({self.thresholds.unsold_inventory_ratio:.0%}).",
                        ],
                        impact="Potential oversupply or pricing mismatch in locality.",
                        confidence=0.8,
                        recommended_action="Review project age, pricing competitiveness, and local demand.",
                    )
                )
                idx += 1

            if total_unsold_all > 0:
                conc = counts["unsold"] / total_unsold_all
                if conc > self.thresholds.concentration_share_threshold:
                    risks.append(
                        RiskResult(
                            risk_id=f"RISK-CONC-{idx:03d}",
                            risk_name=f"Inventory concentration in {loc}",
                            category="Concentration risk",
                            severity="medium",
                            evidence=[f"{loc} holds {conc:.1%} of all unsold inventory."],
                            impact="Portfolio exposure heavily concentrated in one locality.",
                            confidence=0.85,
                            recommended_action="Diversify upcoming launches across other localities.",
                        )
                    )
                    idx += 1
        return risks

    def evaluate_developer_risks(
        self,
        project_rows: List[Dict[str, Any]],
        current_date: Optional[str] = None,
    ) -> List[RiskResult]:
        ref_date = current_date or date.today().isoformat()
        dev_delayed: Dict[str, int] = defaultdict(int)
        for p in project_rows:
            status = str(p.get("project_status", "")).strip().lower()
            poss = str(p.get("possession_date", "")).strip()
            if status != "completed" and poss and poss < ref_date:
                dev_delayed[str(p.get("developer_id", "Unknown"))] += 1

        risks: List[RiskResult] = []
        for idx, (dev, count) in enumerate(dev_delayed.items(), start=1):
            if count >= self.thresholds.delayed_projects_threshold:
                risks.append(
                    RiskResult(
                        risk_id=f"RISK-DEV-{idx:03d}",
                        risk_name=f"Project delivery delays for {dev}",
                        category="Developer risk",
                        severity="medium",
                        evidence=[
                            f"{count} non-completed project(s) have possession_date < {current_date}.",
                            "Note: Delays alone do not establish financial distress.",
                        ],
                        impact="Possession timeline slippage may affect buyer confidence.",
                        confidence=0.75,
                        recommended_action="Verify construction milestones and RERA filings before conclusions.",
                    )
                )
        return risks

