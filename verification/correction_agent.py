"""Routes verification failures to the responsible engine."""

from typing import Dict, List

CORRECTION_ROUTES: Dict[str, str] = {
    "incorrect_formula": "Metrics engine",
    "wrong_column_mapping": "Planner / mapping component",
    "wrong_aggregation": "Metrics engine",
    "invalid_benchmark": "Benchmark engine",
    "statistical_issue": "Risk / analytics engine",
    "unsupported_explanation": "Insight engine",
}


class CorrectionAgent:
    """Maps failed verification checks to target components for self-correction."""

    def route_failures(self, failed_checks: List[str]) -> Dict[str, str]:
        return {
            chk: CORRECTION_ROUTES.get(chk, "Human review")
            for chk in failed_checks
        }

