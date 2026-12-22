"""Tests for P1 distributed tracing, operational metrics, and alerting."""

from orchestration.observability import ObservabilityCollector, SpanRecord


def test_observability_spans_metrics_and_alerts():
    obs = ObservabilityCollector()
    obs.record_span(
        SpanRecord(
            execution_id="exec_1",
            node_name="metric_calculator",
            start_time="2026-12-22T14:00:00Z",
            end_time="2026-12-22T14:00:00.120Z",
            duration_ms=120.0,
            input_ref="ds_001",
            output_ref="metric_set_1",
            status="ok",
        )
    )
    assert len(obs.get_spans("exec_1")) == 1

    metrics = obs.compute_operational_metrics(
        total_workflows=10,
        succeeded_workflows=8,
        llm_calls=10,
        llm_fallbacks=5,
        verifications=10,
        verification_rejections=3,
        human_escalations=2,
        dataset_uploads=10,
        dataset_rejections=1,
    )
    assert metrics.workflow_success_rate == 0.8
    assert metrics.avg_workflow_latency_ms == 120.0

    alerts = obs.evaluate_alerts(metrics)
    assert len(alerts) == 3

