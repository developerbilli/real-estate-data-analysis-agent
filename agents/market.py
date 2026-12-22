"""Market Agent: Residential vs Commercial comparisons and New Launch opportunity scoring."""

from collections import defaultdict
from statistics import median
from typing import Any, Dict, List

from .models import ProjectRecord


class MarketAgent:
    """Compares property types and ranks areas for new residential project launches."""

    def compare_residential_vs_commercial(self, records: List[ProjectRecord]) -> Dict[str, Any]:
        summary: Dict[str, Dict[str, Any]] = {}
        for ptype in ("Residential", "Commercial"):
            subset = [r for r in records if r.property_type == ptype]
            total_units = sum(r.total_units for r in subset)
            avail_units = sum(r.available_units for r in subset)
            sold_units = sum(r.sold_units for r in subset)
            ppsf_vals = [r.price_per_sqft for r in subset if r.price_per_sqft is not None]
            avg_ppsf = round(sum(ppsf_vals) / len(ppsf_vals), 2) if ppsf_vals else 0.0
            sold_pct = round((sold_units / total_units) * 100, 2) if total_units else 0.0

            summary[ptype] = {
                "projects": len(subset),
                "available_units": avail_units,
                "avg_price_per_sqft": avg_ppsf,
                "inventory_sold_pct": sold_pct,
            }

        return {"residential_vs_commercial": summary}

    def recommend_launch_areas(self, records: List[ProjectRecord], top_n: int = 3) -> Dict[str, Any]:
        res_records = [r for r in records if r.property_type == "Residential"]
        by_area: Dict[str, List[ProjectRecord]] = defaultdict(list)
        for r in res_records:
            by_area[r.area].append(r)

        ranked = []
        for area, items in by_area.items():
            total_u = sum(r.total_units for r in items)
            sold_u = sum(r.sold_units for r in items)
            avail_u = sum(r.available_units for r in items)
            absorption = (sold_u / total_u) if total_u else 0.0
            ppsf_vals = [r.price_per_sqft for r in items if r.price_per_sqft is not None]
            avg_ppsf = round(sum(ppsf_vals) / len(ppsf_vals), 2) if ppsf_vals else 0.0
            med_ppsf = round(median(ppsf_vals), 2) if ppsf_vals else 0.0
            competition = len(items)

            # Opportunity score favors high absorption, lower competition, and lower unsold supply
            score = round((absorption * 100) - (competition * 0.4) - (avail_u * 0.01), 2)
            ranked.append({
                "area": area,
                "opportunity_score": score,
                "absorption_rate_pct": round(absorption * 100, 2),
                "competing_projects": competition,
                "available_units": avail_u,
                "avg_price_per_sqft": avg_ppsf,
                "median_price_per_sqft": med_ppsf,
            })

        ranked.sort(key=lambda x: x["opportunity_score"], reverse=True)
        return {
            "launch_shortlist": ranked[:top_n],
            "missing_inputs_warning": (
                "Profitability cannot be declared without construction costs, financing terms, "
                "land acquisition cost, and forward demand forecasts."
            ),
        }

