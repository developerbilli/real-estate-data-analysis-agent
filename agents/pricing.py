"""Pricing Agent: area-wise price/sqft intelligence and INR price segmentation."""

from collections import defaultdict
from statistics import median
from typing import Any, Dict, List

from .models import ProjectRecord


class PricingAgent:
    """Computes location-based pricing and price-band segmentation."""

    def analyze_area_pricing(self, records: List[ProjectRecord]) -> Dict[str, Any]:
        area_ppsf: Dict[str, List[float]] = defaultdict(list)
        area_avail: Dict[str, int] = defaultdict(int)

        for r in records:
            if r.price_per_sqft is not None:
                area_ppsf[r.area].append(r.price_per_sqft)
            area_avail[r.area] += r.available_units

        area_stats = []
        for area, vals in area_ppsf.items():
            area_stats.append({
                "area": area,
                "avg_price_per_sqft": round(sum(vals) / len(vals), 2),
                "median_price_per_sqft": round(median(vals), 2),
                "project_count": len(vals),
                "available_units": area_avail[area],
            })

        by_price_desc = sorted(area_stats, key=lambda x: x["avg_price_per_sqft"], reverse=True)
        by_price_asc = sorted(area_stats, key=lambda x: x["avg_price_per_sqft"])

        return {
            "areas_covered": len(area_stats),
            "most_expensive_areas": by_price_desc[:5],
            "most_affordable_areas": by_price_asc[:5],
            "all_area_pricing": by_price_desc,
        }

    def segment_by_price(self, records: List[ProjectRecord]) -> Dict[str, Any]:
        # Price bands in INR: 1 lakh = 100,000; 1 crore = 10,000,000
        segments = {
            "under_25_lakh": 0,
            "25_to_50_lakh": 0,
            "50_lakh_to_1_crore": 0,
            "above_1_crore": 0,
        }
        under_50_lakh_projects = []

        for r in records:
            if r.price is None:
                continue
            if r.price < 2_500_000:
                segments["under_25_lakh"] += 1
                under_50_lakh_projects.append(r.project_id)
            elif r.price <= 5_000_000:
                segments["25_to_50_lakh"] += 1
                under_50_lakh_projects.append(r.project_id)
            elif r.price <= 10_000_000:
                segments["50_lakh_to_1_crore"] += 1
            else:
                segments["above_1_crore"] += 1

        return {
            "price_segments": segments,
            "under_50_lakh_count": len(under_50_lakh_projects),
        }

