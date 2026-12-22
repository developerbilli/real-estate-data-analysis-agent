"""Shared data models for the Real Estate Market Intelligence Agent."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class ProjectRecord:
    project_id: str
    project_name: str
    property_type: str
    area: str
    price: Optional[float]
    price_per_sqft: Optional[float]
    total_units: int
    available_units: int
    sold_units: int
    project_status: str
    possession_date: str
    developer: str


@dataclass
class DataAnomaly:
    project_id: str
    anomaly_type: str
    description: str
    requires_human_review: bool = False
    suggested_action: str = ""
    resolved: bool = False


@dataclass
class ProfilingReport:
    total_rows: int
    columns: List[str]
    anomalies: List[DataAnomaly] = field(default_factory=list)
    clean_records: List[ProjectRecord] = field(default_factory=list)


@dataclass
class VerificationResult:
    passed: bool
    checks_run: List[str]
    discrepancies: List[str] = field(default_factory=list)


@dataclass
class IntelligenceReport:
    question: str
    plan: List[str]
    metrics: Dict[str, Any]
    insights: List[str]
    risks: List[str]
    recommendations: List[str]
    verification: VerificationResult
    human_review_items: List[DataAnomaly] = field(default_factory=list)

