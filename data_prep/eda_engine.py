"""Automated 6-category Exploratory Data Analysis (EDA) for Real Estate."""

from statistics import mean, median
from typing import Any, Dict, List


def run_automated_eda(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Produce structured EDA across quality, univariate, bivariate, time-series, geospatial, and anomaly views."""
    if not rows:
        return {"row_count": 0, "categories": {}}

    prices = [float(r["price"]) for r in rows if r.get("price") is not None]
    areas = [float(r["area_sqft"]) for r in rows if r.get("area_sqft") is not None]
    localities = {}
    for r in rows:
        loc = str(r.get("locality") or "Unknown")
        localities[loc] = localities.get(loc, 0) + 1

    return {
        "row_count": len(rows),
        "categories": {
            "data_quality": {
                "missing_price_count": sum(1 for r in rows if r.get("price") is None),
                "missing_area_count": sum(1 for r in rows if r.get("area_sqft") is None),
            },
            "univariate": {
                "avg_price": round(mean(prices), 2) if prices else None,
                "median_price": round(median(prices), 2) if prices else None,
                "avg_area_sqft": round(mean(areas), 2) if areas else None,
            },
            "geospatial": {
                "locality_counts": localities,
            },
            "bivariate": {
                "price_vs_area_pairs": sum(1 for r in rows if r.get("price") is not None and r.get("area_sqft") is not None),
            },
            "time_series": {
                "dated_records": sum(1 for r in rows if r.get("transaction_date") or r.get("launch_date")),
            },
            "anomaly": {
                "non_positive_price_count": sum(1 for p in prices if p <= 0),
                "non_positive_area_count": sum(1 for a in areas if a <= 0),
            },
        },
    }

