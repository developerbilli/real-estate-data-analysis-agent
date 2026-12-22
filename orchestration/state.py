"""Central typed AgentState for the multi-agent workflow."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class AgentState(BaseModel):
    task_id: str
    dataset_ids: List[str] = Field(default_factory=list)
    dataset_version: int = 1
    user_query: str
    current_node: str = "load_dataset"
    analysis_plan: Optional[Dict[str, Any]] = None
    data_profile: Optional[Dict[str, Any]] = None
    quality_report: Optional[Dict[str, Any]] = None
    metrics: List[Dict[str, Any]] = Field(default_factory=list)
    benchmarks: List[Dict[str, Any]] = Field(default_factory=list)
    risks: List[Dict[str, Any]] = Field(default_factory=list)
    insights: List[Dict[str, Any]] = Field(default_factory=list)
    recommendations: List[Dict[str, Any]] = Field(default_factory=list)
    forecast_summary: Optional[Dict[str, Any]] = None
    policy_metadata: Optional[Dict[str, Any]] = None
    verification_result: Optional[Dict[str, Any]] = None
    correction_history: List[Dict[str, Any]] = Field(default_factory=list)
    completed_steps: List[str] = Field(default_factory=list)
    approval_status: str = "not_required"  # not_required | pending | approved | rejected
    pending_approval_id: Optional[str] = None
    iteration_count: int = 0
    execution_status: str = "running"  # running | paused | completed | blocked | failed
    final_report: Optional[Dict[str, Any]] = None

