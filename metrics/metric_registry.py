"""Centralized metric registry and MetricResult provenance schema."""

from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class MetricDefinition(BaseModel):
    metric_id: str
    name: str
    category: str
    formula: str
    required_columns: List[str]
    unit: str
    aggregation_level: str  # unit | project | locality | portfolio
    filters: Dict[str, Any] = Field(default_factory=dict)
    exclusions: List[str] = Field(default_factory=list)
    time_period: str = "current_snapshot"
    missing_data_policy: str = "exclude_nulls"
    version: str = "1.0"


class MetricResult(BaseModel):
    metric_name: str
    value: Optional[float] = None
    unit: str
    formula: str
    dataset_id: str
    source_columns: List[str]
    filters_applied: Dict[str, Any] = Field(default_factory=dict)
    calculation_timestamp: str
    status: str  # ok | insufficient_data | invalid_denominator
    limitations: List[str] = Field(default_factory=list)


METRIC_REGISTRY: Dict[str, Dict[str, Any]] = {
    # Inventory
    "total_units": {"category": "Inventory", "unit": "units", "formula": "count(distinct unit_id)"},
    "available_units": {"category": "Inventory", "unit": "units", "formula": "count(distinct unit_id where status == 'Available')"},
    "sold_units": {"category": "Inventory", "unit": "units", "formula": "count(distinct unit_id where status == 'Sold')"},
    "unsold_units": {"category": "Inventory", "unit": "units", "formula": "count(distinct unit_id where status in {'Available', 'Reserved'})"},
    # Pricing
    "avg_price": {"category": "Pricing", "unit": "INR", "formula": "mean(price)"},
    "median_price": {"category": "Pricing", "unit": "INR", "formula": "median(price)"},
    "min_price": {"category": "Pricing", "unit": "INR", "formula": "min(price)"},
    "max_price": {"category": "Pricing", "unit": "INR", "formula": "max(price)"},
    "avg_price_per_sqft": {"category": "Pricing", "unit": "INR/sqft", "formula": "mean(price / area_sqft)"},
    # Sales & Performance
    "total_sales_count": {"category": "Sales", "unit": "transactions", "formula": "count(distinct transaction_id)"},
    "total_sales_value": {"category": "Sales", "unit": "INR", "formula": "sum(transaction_price)"},
    "sales_absorption_rate": {"category": "Performance", "unit": "%", "formula": "(units_sold / avg_available_inventory) * 100"},
    # Location & Developer
    "area_wise_inventory": {"category": "Location", "unit": "table", "formula": "groupby(locality) -> total, available"},
    "developer_sales_value": {"category": "Developer", "unit": "INR", "formula": "groupby(developer_id) -> sum(transaction_price)"},
    # Time-series
    "mom_price_change_pct": {"category": "Time-series", "unit": "%", "formula": "((avg_price_t - avg_price_t_1) / avg_price_t_1) * 100"},
    "monthly_sales_growth_pct": {"category": "Time-series", "unit": "%", "formula": "((sales_t - sales_t_1) / sales_t_1) * 100"},
}


TYPED_METRIC_REGISTRY: Dict[str, MetricDefinition] = {
    "available_units": MetricDefinition(
        metric_id="available_units",
        name="Available Inventory",
        category="Inventory",
        formula="count(distinct unit_id)",
        required_columns=["unit_id", "availability_status"],
        unit="units",
        aggregation_level="project",
        filters={"availability_status": "available"},
        exclusions=["blocked", "sold", "reserved"],
        version="1.0",
    ),
    "avg_price_per_sqft": MetricDefinition(
        metric_id="avg_price_per_sqft",
        name="Average Price Per Sqft",
        category="Pricing",
        formula="mean(price / area_sqft)",
        required_columns=["unit_id", "price", "area_sqft"],
        unit="INR/sqft",
        aggregation_level="unit",
        exclusions=["price <= 0", "area_sqft <= 0"],
        version="1.0",
    ),
}


def list_metrics_by_category() -> Dict[str, List[str]]:
    grouped: Dict[str, List[str]] = {}
    for name, meta in METRIC_REGISTRY.items():
        grouped.setdefault(meta["category"], []).append(name)
    return grouped

