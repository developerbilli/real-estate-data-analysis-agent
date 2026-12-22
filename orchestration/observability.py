"""Production-grade observability: distributed spans, operational metrics, and alerts."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class SpanRecord(BaseModel):
    execution_id: str
    node_name: str
    start_time: str
    end_time: str
    duration_ms: float
    input_ref: Optional[str] = None
    output_ref: Optional[str] = None
    status: str  # ok | error | fallback
    error_details: Optional[str] = None
    retry_count: int = 0
    model_version: Optional[str] = None


class OperationalMetrics(BaseModel):
    workflow_success_rate: float
    avg_workflow_latency_ms: float
    llm_fallback_rate: float
    verification_rejection_rate: float
    human_escalation_rate: float
    dataset_rejection_rate: float


class ObservabilityCollector:
    """Collects PII-safe spans, computes operational KPIs, and evaluates alerts."""

    def __init__(self) -> None:
        self._spans: List[SpanRecord] = []

    def record_span(self, span: SpanRecord) -> None:
        self._spans.append(span)

    def get_spans(self, execution_id: Optional[str] = None) -> List[SpanRecord]:
        if execution_id is None:
            return list(self._spans)
        return [s for s in self._spans if s.execution_id == execution_id]

    def compute_operational_metrics(
        self,
        total_workflows: int,
        succeeded_workflows: int,
        llm_calls: int,
        llm_fallbacks: int,
        verifications: int,
        verification_rejections: int,
        human_escalations: int,
        dataset_uploads: int,
        dataset_rejections: int,
    ) -> OperationalMetrics:
        def _rate(num: int, den: int) -> float:
            return round(num / den, 4) if den > 0 else 0.0

        avg_lat = (
            round(sum(s.duration_ms for s in self._spans) / len(self._spans), 2)
            if self._spans
            else 0.0
        )
        return OperationalMetrics(
            workflow_success_rate=_rate(succeeded_workflows, total_workflows),
            avg_workflow_latency_ms=avg_lat,
            llm_fallback_rate=_rate(llm_fallbacks, llm_calls),
            verification_rejection_rate=_rate(verification_rejections, verifications),
            human_escalation_rate=_rate(human_escalations, total_workflows),
            dataset_rejection_rate=_rate(dataset_rejections, dataset_uploads),
        )

    def evaluate_alerts(
        self,
        metrics: OperationalMetrics,
        max_failure_rate: float = 0.10,
        max_llm_fallback_rate: float = 0.30,
        max_verification_rejection_rate: float = 0.20,
    ) -> List[str]:
        alerts: List[str] = []
        failure_rate = round(1.0 - metrics.workflow_success_rate, 4)
        if failure_rate > max_failure_rate:
            alerts.append(f"ALERT: Workflow failure rate ({failure_rate:.1%}) exceeds {max_failure_rate:.1%}.")
        if metrics.llm_fallback_rate > max_llm_fallback_rate:
            alerts.append(f"ALERT: LLM fallback rate ({metrics.llm_fallback_rate:.1%}) exceeds {max_llm_fallback_rate:.1%}.")
        if metrics.verification_rejection_rate > max_verification_rejection_rate:
            alerts.append(
                f"ALERT: Verification rejection rate ({metrics.verification_rejection_rate:.1%}) "
                f"exceeds {max_verification_rejection_rate:.1%}."
            )
        return alerts

