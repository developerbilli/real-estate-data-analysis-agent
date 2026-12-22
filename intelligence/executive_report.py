"""Reproducible executive reporting with methodology, freshness, and limitations."""

from typing import Any, Dict, List
from pydantic import BaseModel, Field


class ExecutiveReport(BaseModel):
    title: str
    dataset_ids: List[str]
    methodology: str
    data_freshness: str
    key_metrics: Dict[str, Any]
    assumptions: List[str] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)

