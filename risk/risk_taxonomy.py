"""Real estate risk taxonomy, configurable thresholds, and RiskResult schema."""

from typing import List, Optional
from pydantic import BaseModel, Field

RISK_CATEGORIES = {
    "Inventory risk",
    "Pricing risk",
    "Market risk",
    "Developer risk",
    "Location risk",
    "Data risk",
    "Concentration risk",
}


class RiskThresholds(BaseModel):
    unsold_inventory_ratio: float = 0.70
    price_decline_pct: float = -0.10
    delayed_projects_threshold: int = 3
    concentration_share_threshold: float = 0.40


class RiskResult(BaseModel):
    risk_id: str
    risk_name: str
    category: str
    severity: str  # low | medium | high | critical
    evidence: List[str] = Field(default_factory=list)
    probability: Optional[float] = None
    impact: str
    confidence: float
    recommended_action: str

