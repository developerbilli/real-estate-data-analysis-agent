"""Manager / Planner Agent: maps user business questions to an execution plan."""

from typing import List


class PlannerAgent:
    """Routes natural-language real estate questions to the required specialist agents."""

    def create_plan(self, question: str) -> List[str]:
        q = question.lower()
        plan = ["data_profiling"]

        if any(k in q for k in ("available", "inventory", "units", "upcoming", "completed", "sold")):
            plan.append("inventory")
        if any(k in q for k in ("price", "sqft", "expensive", "affordable", "lakh", "crore", "under")):
            plan.append("pricing")
        if any(k in q for k in ("compare", "commercial", "residential", "launch", "focus", "new project")):
            plan.append("market")
        if any(k in q for k in ("risk", "unsold", "delayed", "oversupply", "launch", "focus")):
            plan.append("risk")

        # Default to full suite if question is broad
        if len(plan) == 1:
            plan.extend(["inventory", "pricing", "market", "risk"])

        plan.append("verification")
        return plan

