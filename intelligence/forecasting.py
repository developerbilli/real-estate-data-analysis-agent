"""Inventory depletion forecasting with honest velocity estimation and uncertainty intervals."""

from datetime import date, datetime
from typing import Any, Dict, List, Optional, Sequence, Tuple
from pydantic import BaseModel, Field


class DepletionForecast(BaseModel):
    months_to_deplete: Optional[float]
    low_estimate_months: Optional[float]
    high_estimate_months: Optional[float]
    status: str  # ok | zero_velocity | depleted | insufficient_velocity_data | invalid_input
    monthly_sales_velocity_used: Optional[float] = None
    velocity_source: str = "explicit"
    assumptions: List[str] = Field(default_factory=list)


def _extract_year_month(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, (datetime, date)):
        return val.strftime("%Y-%m")
    text = str(val).strip()
    if len(text) >= 7 and text[4] in ("-", "/") and text[:4].isdigit() and text[5:7].isdigit():
        m = int(text[5:7])
        if 1 <= m <= 12:
            return f"{text[:4]}-{m:02d}"
    return None


def estimate_monthly_sales_velocity(rows: Sequence[Dict[str, Any]]) -> Tuple[Optional[float], str]:
    """Estimate monthly sales velocity strictly from dated sold/transaction records.

    Returns (velocity, source_label). Never fabricates velocity from cumulative sold_units.
    """
    sold_months: List[str] = []
    for r in rows:
        status = str(r.get("availability_status") or "").strip().lower()
        t_date = r.get("transaction_date")
        if t_date and (status == "sold" or "transaction_id" in r):
            ym = _extract_year_month(t_date)
            if ym:
                sold_months.append(ym)

    if not sold_months:
        return None, "insufficient_transaction_history"

    sorted_ym = sorted(sold_months)
    py, pm = int(sorted_ym[0][:4]), int(sorted_ym[0][5:7])
    cy, cm = int(sorted_ym[-1][:4]), int(sorted_ym[-1][5:7])
    month_span = max(1, (cy * 12 + cm) - (py * 12 + pm) + 1)
    velocity = round(len(sold_months) / month_span, 4)
    return velocity, f"observed_transactions_{month_span}m"


def forecast_inventory_depletion(
    available_units: int,
    monthly_sales_velocity: Optional[float],
    uncertainty_pct: float = 0.20,
    velocity_source: str = "explicit",
) -> DepletionForecast:
    """Constant-velocity baseline depletion forecast with inverted velocity-uncertainty bounds."""
    if available_units < 0 or not (0.0 <= uncertainty_pct < 1.0):
        return DepletionForecast(
            months_to_deplete=None,
            low_estimate_months=None,
            high_estimate_months=None,
            status="invalid_input",
            velocity_source=velocity_source,
            assumptions=["available_units must be >= 0 and uncertainty_pct must be in [0, 1)."],
        )

    if available_units == 0:
        return DepletionForecast(
            months_to_deplete=0.0,
            low_estimate_months=0.0,
            high_estimate_months=0.0,
            status="depleted",
            monthly_sales_velocity_used=monthly_sales_velocity,
            velocity_source=velocity_source,
            assumptions=["No available units remaining."],
        )

    if monthly_sales_velocity is None:
        return DepletionForecast(
            months_to_deplete=None,
            low_estimate_months=None,
            high_estimate_months=None,
            status="insufficient_velocity_data",
            monthly_sales_velocity_used=None,
            velocity_source=velocity_source,
            assumptions=[
                "Monthly sales velocity requires dated transaction history; cumulative sold_units is not a monthly rate."
            ],
        )

    if monthly_sales_velocity <= 0:
        return DepletionForecast(
            months_to_deplete=None,
            low_estimate_months=None,
            high_estimate_months=None,
            status="zero_velocity",
            monthly_sales_velocity_used=0.0,
            velocity_source=velocity_source,
            assumptions=["Observed monthly sales velocity is 0; depletion timeline is undefined."],
        )

    base = available_units / monthly_sales_velocity
    high_vel = monthly_sales_velocity * (1.0 + uncertainty_pct)
    low_vel = max(monthly_sales_velocity * (1.0 - uncertainty_pct), 1e-6)
    return DepletionForecast(
        months_to_deplete=round(base, 2),
        low_estimate_months=round(available_units / high_vel, 2),
        high_estimate_months=round(available_units / low_vel, 2),
        status="ok",
        monthly_sales_velocity_used=round(monthly_sales_velocity, 4),
        velocity_source=velocity_source,
        assumptions=[
            f"Constant-velocity baseline with ±{uncertainty_pct:.0%} symmetric velocity band (not a calibrated statistical CI).",
            "Higher velocity produces lower months-to-deplete (inverted bounds).",
        ],
    )
