"""Formal Feature Registry and Automated Feature Engineering for Real Estate."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel


class FeatureDefinition(BaseModel):
    name: str
    definition: str
    formula: str
    required_columns: List[str]
    unit: str
    version: str = "1.0"
    business_interpretation: str


FEATURE_REGISTRY: Dict[str, FeatureDefinition] = {
    "price_per_sqft": FeatureDefinition(
        name="price_per_sqft",
        definition="Unit price divided by area in square feet.",
        formula="price / area_sqft",
        required_columns=["price", "area_sqft"],
        unit="INR/sqft",
        business_interpretation="Standardizes property valuation across different unit sizes.",
    ),
    "inventory_ratio": FeatureDefinition(
        name="inventory_ratio",
        definition="Percentage of total project units currently available.",
        formula="(available_units / total_units) * 100",
        required_columns=["available_units", "total_units"],
        unit="%",
        business_interpretation="Measures remaining unsold supply pressure.",
    ),
    "price_segment": FeatureDefinition(
        name="price_segment",
        definition="Market tier classification based on INR price.",
        formula="Budget (<50L), Mid-range (50L-1.5Cr), Premium (>1.5Cr)",
        required_columns=["price"],
        unit="category",
        business_interpretation="Enables segment-level demand and pricing analysis.",
    ),
}


def engineer_features(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Apply registered deterministic feature engineering without mutating input rows."""
    enriched: List[Dict[str, Any]] = []
    for row in rows:
        out = dict(row)
        price = row.get("price")
        area = row.get("area_sqft")
        if price is not None and area is not None and float(area) > 0:
            out["price_per_sqft"] = round(float(price) / float(area), 2)
        if price is not None:
            p = float(price)
            if p < 5_000_000:
                out["price_segment"] = "Budget"
            elif p <= 15_000_000:
                out["price_segment"] = "Mid-range"
            else:
                out["price_segment"] = "Premium"
        avail = row.get("available_units")
        total = row.get("total_units")
        if avail is not None and total is not None and float(total) > 0:
            out["inventory_ratio"] = round((float(avail) / float(total)) * 100.0, 2)
        enriched.append(out)
    return enriched

