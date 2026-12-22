"""Orchestrator: coordinates all agents, surfaces human review, and builds the final report."""

from pathlib import Path
from typing import Any, Dict, List

from .data_profiling import DataProfilingAgent
from .inventory import InventoryAgent
from .market import MarketAgent
from .models import IntelligenceReport
from .planner import PlannerAgent
from .pricing import PricingAgent
from .risk import RiskAgent
from .verification import VerificationAgent


class RealEstateOrchestrator:
    """End-to-end coordinator for Real Estate Market Intelligence & Inventory Analysis."""

    def __init__(self) -> None:
        self.profiler = DataProfilingAgent()
        self.planner = PlannerAgent()
        self.inventory = InventoryAgent()
        self.pricing = PricingAgent()
        self.market = MarketAgent()
        self.risk = RiskAgent()
        self.verifier = VerificationAgent()

    def answer_question(self, csv_path: Path, question: str) -> IntelligenceReport:
        plan = self.planner.create_plan(question)
        profiling = self.profiler.profile_csv(csv_path)
        records = profiling.clean_records

        metrics: Dict[str, Any] = {}
        insights: List[str] = []
        risks: List[str] = []
        recommendations: List[str] = []

        if "inventory" in plan:
            inv = self.inventory.analyze(records)
            metrics.update(inv)
            insights.append(
                f"Inventory: {inv['residential_projects']} Residential and "
                f"{inv['commercial_projects']} Commercial projects ({inv['total_available_units']:,} "
                f"available units; {inv['percent_inventory_sold']}% sold)."
            )

        if "pricing" in plan:
            area_p = self.pricing.analyze_area_pricing(records)
            seg_p = self.pricing.segment_by_price(records)
            metrics.update(area_p)
            metrics.update(seg_p)
            if area_p["most_expensive_areas"]:
                top_a = area_p["most_expensive_areas"][0]
                low_a = area_p["most_affordable_areas"][0]
                insights.append(
                    f"Pricing: Most expensive is {top_a['area']} "
                    f"(₹{top_a['avg_price_per_sqft']:,.0f}/sqft); most affordable is "
                    f"{low_a['area']} (₹{low_a['avg_price_per_sqft']:,.0f}/sqft)."
                )
            insights.append(
                f"Price Segmentation: {seg_p['under_50_lakh_count']} projects available under ₹50 lakh."
            )

        if "market" in plan:
            comp = self.market.compare_residential_vs_commercial(records)
            metrics.update(comp)
            res_c = comp["residential_vs_commercial"]["Residential"]
            com_c = comp["residential_vs_commercial"]["Commercial"]
            insights.append(
                f"Res vs Com: Residential avg ₹{res_c['avg_price_per_sqft']:,.0f}/sqft "
                f"({res_c['inventory_sold_pct']}% sold) vs Commercial avg "
                f"₹{com_c['avg_price_per_sqft']:,.0f}/sqft ({com_c['inventory_sold_pct']}% sold)."
            )
            if any(k in question.lower() for k in ("launch", "focus", "new project")):
                launch = self.market.recommend_launch_areas(records)
                metrics.update(launch)
                top_areas = ", ".join(x["area"] for x in launch["launch_shortlist"])
                recommendations.append(f"Top candidate areas for new residential launch: {top_areas}.")
                recommendations.append(launch["missing_inputs_warning"])

        if "risk" in plan:
            r_out = self.risk.analyze_risks(records)
            metrics.update(r_out)
            risks.extend(r_out["risk_flags"])

        verification = self.verifier.verify(records, metrics)
        human_review = [a for a in profiling.anomalies if a.requires_human_review]

        return IntelligenceReport(
            question=question,
            plan=plan,
            metrics=metrics,
            insights=insights,
            risks=risks,
            recommendations=recommendations,
            verification=verification,
            human_review_items=human_review,
        )

