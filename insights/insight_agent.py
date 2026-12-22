"""Insight Agent: converts validated metrics, risks, and benchmarks into evidence-linked insights."""

import json
import os
import urllib.request
from typing import Any, Dict, List, Optional

from .evidence_linker import EvidenceRef, LinkedInsight


class InsightAgent:
    """Synthesizes validated analytical outputs using Ollama (Qwen2.5/Llama) or deterministic rules."""

    def __init__(self, model: Optional[str] = None, ollama_url: str = "http://127.0.0.1:11434/api/generate") -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        self.ollama_url = ollama_url

    def _call_ollama(self, prompt: str) -> Optional[str]:
        payload = json.dumps({"model": self.model, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            self.ollama_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                return data.get("response")
        except Exception:
            return None

    def generate_insights(
        self,
        metrics: Dict[str, Dict[str, Any]],
        risks: List[Dict[str, Any]],
        benchmarks: Optional[Dict[str, Any]] = None,
        use_llm: bool = False,
    ) -> List[LinkedInsight]:
        insights: List[LinkedInsight] = []
        idx = 1

        # 1. Pricing + Benchmark + Risk synthesis
        for r in risks:
            rid = r.get("risk_id", f"RISK-{idx:03d}")
            cat = "Negative performance" if "unsold" in r.get("risk_name", "").lower() else "Operational concerns"
            summary = f"{r.get('risk_name')}: {'; '.join(r.get('evidence', []))}"

            if use_llm:
                llm_text = self._call_ollama(
                    f"Summarize this real estate finding cautiously without claiming causation: {summary}"
                )
                if llm_text:
                    summary = llm_text.strip()

            insights.append(
                LinkedInsight(
                    insight_id=f"INS-{idx:03d}",
                    category=cat,
                    summary=summary,
                    evidence=EvidenceRef(
                        metric_ids=list(metrics.keys())[:2],
                        risk_ids=[rid],
                        benchmark_ids=list((benchmarks or {}).keys()),
                        dataset_ids=[m.get("dataset_id", "ds_default") for m in list(metrics.values())[:1]],
                    ),
                    assumptions=["Current unit availability statuses reflect active market inventory."],
                    confidence="medium",
                    missing_information=["Forward demand forecast", "Construction cost & financing"],
                    alternative_explanations=["Recent project launch may temporarily inflate unsold ratio."],
                )
            )
            idx += 1

        # 2. Positive / Market opportunity insight from metrics
        if "avg_price_per_sqft" in metrics:
            m = metrics["avg_price_per_sqft"]
            insights.append(
                LinkedInsight(
                    insight_id=f"INS-{idx:03d}",
                    category="Positive performance" if not risks else "Data limitations",
                    summary=f"Average price per sqft is ₹{m.get('value')} ({m.get('status')}).",
                    evidence=EvidenceRef(
                        metric_ids=["avg_price_per_sqft"],
                        dataset_ids=[m.get("dataset_id", "ds_default")],
                    ),
                    confidence="high" if m.get("status") == "ok" else "low",
                    missing_information=["Unit-level quality/amenity adjustments"],
                )
            )

        return insights

