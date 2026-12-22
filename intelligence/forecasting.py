"""Inventory depletion forecasting with uncertainty intervals."""

from typing import Optional
from pydantic import BaseModel


class DepletionForecast(BaseModel):
    months_to_deplete: Optional[float]
    low_estimate_months: Optional[float]
    high_estimate_months: Optional[float]
    status: str  # ok | zero_velocity


def forecast_inventory_depletion(
    available_units: int,
    monthly_sales_velocity: float,
    uncertainty_pct: float = 0.20,
) -> DepletionForecast:
    """Constant-velocity baseline depletion forecast with inverted velocity-uncertainty bounds."""
    if monthly_sales_velocity <= 0:
        return DepletionForecast(
            months_to_deplete=None,
            low_estimate_months=None,
            high_estimate_months=None,
            status="zero_velocity",
        )
    base = available_units / monthly_sales_velocity
    high_vel = monthly_sales_velocity * (1.0 + uncertainty_pct)
    low_vel = max(monthly_sales_velocity * (1.0 - uncertainty_pct), 1e-6)
    return DepletionForecast(
        months_to_deplete=round(base, 2),
        low_estimate_months=round(available_units / high_vel, 2),
        high_estimate_months=round(available_units / low_vel, 2),
        status="ok",
    )

