"""Pydantic schemas for analytical planning and question understanding."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class QuestionEntities(BaseModel):
    domain: str = "Real estate"
    property_type: Optional[str] = None
    geography: Optional[str] = None
    analyses: List[str] = Field(default_factory=list)
    group_by: List[str] = Field(default_factory=list)
    output_style: str = "Ranked results"


class AnalysisPlan(BaseModel):
    objective: str
    datasets: List[str]
    filters: Dict[str, Any] = Field(default_factory=dict)
    metrics: List[str]
    group_by: List[str] = Field(default_factory=list)
    analysis_methods: List[str] = Field(default_factory=list)
    benchmark_requirements: List[str] = Field(default_factory=list)
    risk_checks: List[str] = Field(default_factory=list)
    output_format: str = "structured_report"
    requires_approval: bool = True


class PlanValidationResult(BaseModel):
    valid: bool
    errors: List[str] = Field(default_factory=list)

