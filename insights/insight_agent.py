"""Insight Agent: converts validated metrics, risks, and benchmarks into evidence-linked insights."""

import json
import os
import urllib.request
from typing import Any, Dict, List, Optional

from .evidence_linker import EvidenceRef, LinkedInsight
from .llm_guard import LLMOutputRejectedError, parse_and_validate_llm_insight, sanitize_untrusted_data_for_prompt


class InsightAgent:
    """Synthesizes validated analytical outputs using Ollama (Qwen2.5/Llama) or deterministic rules."""

    def __init__(self, model: Optional[str] = None, ollama_url: Optional[str] = None) -> None:
        self.model = model or os.getenv("OLLAMA_MODEL", "qwen2.5:7b")
        self.ollama_url = ollama_url or os.getenv("OLLAMA_URL", "http://127.0.0.1:11434/api/generate")

    def _call_ollama(self, prompt: str) -> Optional[str]:
        if not self.ollama_url.startswith(("http://", "https://")):
            raise ValueError("OLLAMA_URL must use http:// or https://")
        payload = json.dumps({"model": self.model, "prompt": prompt, "stream": False}).encode("utf-8")
        req = urllib.request.Request(
            self.ollama_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=5) as resp:  # nosec B310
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
        valid_metric_ids = set(metrics.keys())
        valid_risk_ids = {r.get("risk_id", f"RISK-{i:03d}") for i, r in enumerate(risks, start=1)}

        for r in risks:
            rid = r.get("risk_id", f"RISK-{idx:03d}")
            cat = "Negative performance" if "unsold" in r.get("risk_name", "").lower() else "Operational concerns"
            summary = f"{r.get('risk_name')}: {'; '.join(r.get('evidence', []))}"
            limitations = []

            if use_llm:
                safe_input = sanitize_untrusted_data_for_prompt(summary)
                prompt = (
                    f"Return JSON matching InsightOutput(title, explanation, metric_ids, risk_ids, confidence, limitations) "
                    f"using only metric_ids={sorted(valid_metric_ids)} and risk_ids={[rid]}. Input: {safe_input}"
                )
                llm_raw = self._call_ollama(prompt)
                if llm_raw:
                    try:
                        parsed = parse_and_validate_llm_insight(llm_raw, valid_metric_ids, valid_risk_ids)
                        summary = parsed.explanation
                    except LLMOutputRejectedError as exc:
                        limitations.append(f"LLM output rejected ({exc}); used deterministic fallback.")
                else:
                    limitations.append("LLM unavailable; used deterministic fallback.")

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
                    missing_information=["Forward demand forecast", "Construction cost & financing"] + limitations,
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

