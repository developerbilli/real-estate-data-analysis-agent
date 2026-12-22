"""Bounded retry manager for self-correction loops."""

from typing import Any, Callable, Dict, List

from .correction_agent import CorrectionAgent
from .verifier import IndependentVerifier, VerificationResult


class RetryManager:
    """Runs bounded verification + correction attempts and escalates safely on exhaustion."""

    def __init__(self, max_retries: int = 2) -> None:
        self.max_retries = max_retries
        self.verifier = IndependentVerifier()
        self.router = CorrectionAgent()

    def run_with_retries(
        self,
        unit_rows: List[Dict[str, Any]],
        initial_metrics: Dict[str, float],
        insight_texts: List[str],
        corrector_fn: Callable[[Dict[str, float], List[str], Dict[str, str]], Dict[str, float]],
    ) -> Dict[str, Any]:
        metrics = dict(initial_metrics)
        error_history: List[List[str]] = []

        for attempt in range(self.max_retries + 1):
            res: VerificationResult = self.verifier.verify(
                unit_rows=unit_rows,
                reported_metrics=metrics,
                insight_texts=insight_texts,
                retry_count=attempt,
            )
            if res.passed:
                return {"verification": res, "metrics": metrics, "error_history": error_history}

            error_history.append(res.issues)
            if attempt == self.max_retries:
                escalated = VerificationResult(
                    passed=False,
                    status="NEEDS_HUMAN_REVIEW",
                    failed_checks=res.failed_checks,
                    issues=res.issues,
                    correction_required=True,
                    retry_count=attempt,
                )
                return {"verification": escalated, "metrics": metrics, "error_history": error_history}

            routes = self.router.route_failures(res.failed_checks)
            metrics = corrector_fn(metrics, res.failed_checks, routes)

        return {"verification": res, "metrics": metrics, "error_history": error_history}

