"""Recommendation Engine and natural-language explanation handler."""

from typing import Any, Dict, List

from .evidence_linker import LinkedInsight


class RecommendationEngine:
    """Generates evidence-linked recommendations and answers 'why/how' questions."""

    def generate_recommendations(self, insights: List[LinkedInsight]) -> List[Dict[str, Any]]:
        recs: List[Dict[str, Any]] = []
        for ins in insights:
            if ins.category in ("Negative performance", "Operational concerns"):
                recs.append({
                    "recommendation": f"Investigate: {ins.summary}",
                    "supporting_insight_id": ins.insight_id,
                    "evidence_metrics": ins.evidence.metric_ids,
                    "evidence_risks": ins.evidence.risk_ids,
                })
        if not recs:
            recs.append({
                "recommendation": "Collect additional transaction history before forecasting.",
                "supporting_insight_id": insights[0].insight_id if insights else None,
                "evidence_metrics": [],
                "evidence_risks": [],
            })
        return recs

    def explain_why(
        self,
        question: str,
        insights: List[LinkedInsight],
        metrics: Dict[str, Dict[str, Any]],
    ) -> str:
        q = question.lower()
        if "how" in q and "average" in q and "avg_price_per_sqft" in metrics:
            m = metrics["avg_price_per_sqft"]
            return (
                f"Average price/sqft ({m.get('value')}) was calculated using formula "
                f"'{m.get('formula')}' on columns {m.get('source_columns')} "
                f"from dataset '{m.get('dataset_id')}'."
            )
        if insights:
            top = insights[0]
            return (
                f"Insight {top.insight_id} ({top.category}): {top.summary} "
                f"| Evidence metrics: {top.evidence.metric_ids}, risks: {top.evidence.risk_ids}."
            )
        return "No supporting insights are available for this query."

