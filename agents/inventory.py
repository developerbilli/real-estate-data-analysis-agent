"""Inventory Agent: available, sold, unsold units, status breakdown, and absorption rates."""

from collections import Counter, defaultdict
from typing import Any, Dict, List

from .models import ProjectRecord


class InventoryAgent:
    """Analyzes project counts, unit availability, and sales absorption."""

    def analyze(self, records: List[ProjectRecord]) -> Dict[str, Any]:
        total_projects = len(records)
        residential = [r for r in records if r.property_type == "Residential"]
        commercial = [r for r in records if r.property_type == "Commercial"]

        total_units = sum(r.total_units for r in records)
        total_available = sum(r.available_units for r in records)
        total_sold = sum(r.sold_units for r in records)
        pct_sold = round((total_sold / total_units) * 100, 2) if total_units else 0.0

        status_counts = dict(Counter(r.project_status for r in records))

        area_available: Dict[str, int] = defaultdict(int)
        for r in records:
            area_available[r.area] += r.available_units

        top_unsold_projects = sorted(
            records, key=lambda r: r.available_units, reverse=True
        )[:5]

        top_available_areas = sorted(
            area_available.items(), key=lambda x: x[1], reverse=True
        )[:5]

        return {
            "total_projects": total_projects,
            "residential_projects": len(residential),
            "commercial_projects": len(commercial),
            "total_units": total_units,
            "total_available_units": total_available,
            "total_sold_units": total_sold,
            "percent_inventory_sold": pct_sold,
            "status_breakdown": status_counts,
            "top_available_areas": top_available_areas,
            "top_unsold_projects": [
                {
                    "project_id": p.project_id,
                    "project_name": p.project_name,
                    "area": p.area,
                    "available_units": p.available_units,
                }
                for p in top_unsold_projects
            ],
        }

