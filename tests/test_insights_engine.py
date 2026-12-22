"""Tests for Phase 8 Insight and Recommendation Engine."""

from insights.evidence_linker import validate_evidence_links
from insights.insight_agent import InsightAgent
from insights.recommendation_engine import RecommendationEngine


def test_evidence_linked_insights_and_recommendations():
    metrics = {
        "avg_price_per_sqft": {
            "value": 8500.0,
            "formula": "mean(price / area_sqft)",
            "source_columns": ["price", "area_sqft"],
            "dataset_id": "ds_001",
            "status": "ok",
        }
    }
    risks = [
        {
            "risk_id": "RISK-LOC-001",
            "risk_name": "High unsold inventory in Area A",
            "evidence": ["72% unsold inventory"],
        }
    ]

    agent = InsightAgent(model="qwen2.5:7b")
    insights = agent.generate_insights(metrics=metrics, risks=risks, use_llm=False)
    assert len(insights) == 2

    for ins in insights:
        errs = validate_evidence_links(ins, valid_metric_ids=set(metrics.keys()), valid_risk_ids={"RISK-LOC-001"})
        assert errs == []

    rec_engine = RecommendationEngine()
    recs = rec_engine.generate_recommendations(insights)
    assert len(recs) >= 1
    assert recs[0]["evidence_risks"] == ["RISK-LOC-001"]

    explanation = rec_engine.explain_why("How was this average calculated?", insights, metrics)
    assert "mean(price / area_sqft)" in explanation

