"""Analytical Planning Agent: entity extraction, clarification, and plan generation."""

from typing import Optional, Tuple

from .intent_classifier import IntentClassifier
from .schemas import AnalysisPlan, QuestionEntities


class AnalyticalPlanner:
    """Converts natural-language questions into structured AnalysisPlans or clarifications."""

    def __init__(self, require_approval_for_routine: bool = True) -> None:
        self.classifier = IntentClassifier()
        self.require_approval_for_routine = require_approval_for_routine

    def extract_entities(self, question: str) -> QuestionEntities:
        q = question.lower()
        prop_type: Optional[str] = None
        if "residential" in q and "commercial" not in q:
            prop_type = "Residential"
        elif "commercial" in q and "residential" not in q:
            prop_type = "Commercial"

        geography: Optional[str] = None
        if "ahmedabad" in q:
            geography = "Ahmedabad"

        analyses = self.classifier.classify(question)
        group_by = ["locality"] if any(k in q for k in ("area", "areas", "locality", "localities")) else []

        return QuestionEntities(
            domain="Real estate",
            property_type=prop_type,
            geography=geography,
            analyses=analyses,
            group_by=group_by,
            output_style="Ranked results + risks" if "risk" in q or "unsold" in q else "Ranked results",
        )

    def check_clarification(self, question: str, entities: QuestionEntities) -> Optional[str]:
        q = question.lower()
        if any(k in q for k in ("cheapest", "most expensive", "best")) and entities.property_type is None:
            if "residential" not in q and "commercial" not in q and "both" not in q:
                return "Should I compare residential properties, commercial properties, or both?"
        return None

    def build_plan(self, question: str) -> Tuple[Optional[AnalysisPlan], Optional[str], QuestionEntities]:
        entities = self.extract_entities(question)
        clarification = self.check_clarification(question, entities)
        if clarification:
            return None, clarification, entities

        filters = {}
        if entities.property_type:
            filters["property_type"] = entities.property_type
        if entities.geography:
            filters["city"] = entities.geography

        metrics = ["avg_price", "avg_price_per_sqft"]
        if "Inventory analysis" in entities.analyses or "Risk detection" in entities.analyses:
            metrics.extend(["available_units", "unsold_ratio"])

        risk_checks = ["high_unsold_inventory"] if "Risk detection" in entities.analyses or "unsold" in question.lower() else []

        plan = AnalysisPlan(
            objective=question,
            datasets=["projects", "units"],
            filters=filters,
            metrics=metrics,
            group_by=entities.group_by,
            analysis_methods=entities.analyses,
            benchmark_requirements=["external_benchmark"] if "Benchmark comparison" in entities.analyses else [],
            risk_checks=risk_checks,
            output_format="ranked_table_with_risks" if risk_checks else "structured_report",
            requires_approval=self.require_approval_for_routine,
        )
        return plan, None, entities

