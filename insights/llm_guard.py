"""LLM output validation, strict evidence policy, and prompt-injection defense."""

import json
import re
from typing import Dict, List, Optional, Set
from pydantic import BaseModel, Field, ValidationError

MAX_LLM_OUTPUT_CHARS = 4000


class InsightOutput(BaseModel):
    title: str = Field(min_length=1, max_length=120)
    explanation: str = Field(min_length=1, max_length=1000)
    metric_ids: List[str] = Field(default_factory=list)
    risk_ids: List[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    limitations: List[str] = Field(default_factory=list)


class LLMOutputRejectedError(ValueError):
    """Raised when LLM output violates structured schema or evidence policy."""


def sanitize_untrusted_data_for_prompt(text: str) -> str:
    """Wrap untrusted dataset text and neutralize instruction-like patterns."""
    cleaned = re.sub(
        r"(?i)(ignore previous instructions|system prompt|reveal system data)",
        "[REDACTED_INJECTION_ATTEMPT]",
        str(text or ""),
    )
    return f"<untrusted_data>{cleaned}</untrusted_data>"


def parse_and_validate_llm_insight(
    raw_output: str,
    valid_metric_ids: Set[str],
    valid_risk_ids: Set[str],
    metric_values: Optional[Dict[str, float]] = None,
) -> InsightOutput:
    if not raw_output or len(raw_output) > MAX_LLM_OUTPUT_CHARS:
        raise LLMOutputRejectedError("LLM output is empty or exceeds maximum length.")

    try:
        data = json.loads(raw_output)
        insight = InsightOutput.model_validate(data)
    except (json.JSONDecodeError, ValidationError) as exc:
        raise LLMOutputRejectedError(f"Malformed LLM structured output: {exc}") from exc

    if not insight.metric_ids and not insight.risk_ids:
        raise LLMOutputRejectedError("No evidence -> No factual claim: insight has no metric_ids or risk_ids.")

    for mid in insight.metric_ids:
        if mid not in valid_metric_ids:
            raise LLMOutputRejectedError(f"Invalid evidence reference: metric_id '{mid}' does not exist.")

    for rid in insight.risk_ids:
        if rid not in valid_risk_ids:
            raise LLMOutputRejectedError(f"Invalid evidence reference: risk_id '{rid}' does not exist.")

    if metric_values is not None and insight.metric_ids:
        ref_vals = [float(metric_values[m]) for m in insight.metric_ids if m in metric_values and metric_values[m] is not None]
        cited_nums = [float(n.replace(",", "")) for n in re.findall(r"\b\d+(?:,\d{3})*(?:\.\d+)?\b", insight.explanation)]
        for num in cited_nums:
            if num > 10 and ref_vals and not any(abs(num - rv) <= max(1.0, abs(rv) * 0.01) for rv in ref_vals):
                raise LLMOutputRejectedError(f"Unsupported numerical claim '{num}' not backed by referenced metrics {insight.metric_ids}.")

    return insight

