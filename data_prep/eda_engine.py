"""Phase 15: Autonomous 6-Category EDA, Statistical Relationship Discovery & EDA Report Generation."""

import math
from datetime import date, datetime
from statistics import mean, median, stdev
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field

from .feature_registry import (
    FeatureValidationReport,
    LeakageReport,
    check_feature_leakage,
    engineer_features,
    validate_features,
)


class EDAReport(BaseModel):
    dataset_id: str
    row_count: int
    eda: Dict[str, Any]
    discovered_relationships: List[Dict[str, Any]] = Field(default_factory=list)
    feature_validation: Optional[Dict[str, Any]] = None
    leakage_report: Optional[Dict[str, Any]] = None
    limitations: List[str] = Field(default_factory=list)
    markdown_report: str = ""


class AnalysisReadyResult(BaseModel):
    rows: List[Dict[str, Any]] = Field(default_factory=list)
    feature_validation: FeatureValidationReport
    leakage_report: Optional[LeakageReport] = None
    eda_report: EDAReport


def _to_finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _quantile(sorted_vals: List[float], q: float) -> Optional[float]:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(sorted_vals[0], 2)
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return round(sorted_vals[lo], 2)
    return round(sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo), 2)


def _numeric_summary(vals: List[float]) -> Dict[str, Any]:
    if not vals:
        return {"count": 0, "mean": None, "median": None, "std": None, "min": None, "q25": None, "q75": None, "p90": None, "max": None}
    s = sorted(vals)
    return {
        "count": len(s),
        "mean": round(mean(s), 2),
        "median": round(median(s), 2),
        "std": round(stdev(s), 2) if len(s) >= 2 else 0.0,
        "min": round(s[0], 2),
        "q25": _quantile(s, 0.25),
        "q75": _quantile(s, 0.75),
        "p90": _quantile(s, 0.90),
        "max": round(s[-1], 2),
    }


def _pearson_corr(xs: List[float], ys: List[float]) -> Optional[float]:
    n = len(xs)
    if n < 3 or n != len(ys):
        return None
    mx = mean(xs)
    my = mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    dy = math.sqrt(sum((y - my) ** 2 for y in ys))
    if dx == 0.0 or dy == 0.0:
        return None
    return round(num / (dx * dy), 4)


def _ols_slope(xs: List[float], ys: List[float]) -> Optional[float]:
    """Return OLS slope (d_y / d_x) for (x, y) pairs when variance of x is non-zero."""
    n = len(xs)
    if n < 3 or n != len(ys):
        return None
    mx = mean(xs)
    my = mean(ys)
    denom = sum((x - mx) ** 2 for x in xs)
    if denom == 0.0:
        return None
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return round(num / denom, 2)


def _rank_values(vals: List[float]) -> List[float]:
    indexed = sorted(enumerate(vals), key=lambda pair: pair[1])
    ranks = [0.0] * len(vals)
    i = 0
    while i < len(indexed):
        j = i
        while j + 1 < len(indexed) and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def _spearman_corr(xs: List[float], ys: List[float]) -> Optional[float]:
    if len(xs) < 3 or len(xs) != len(ys):
        return None
    return _pearson_corr(_rank_values(xs), _rank_values(ys))


def _iqr_outliers(pairs: List[Tuple[str, float]]) -> Dict[str, Any]:
    if len(pairs) < 4:
        return {
            "outlier_count": 0,
            "outlier_unit_ids": [],
            "lower_bound": None,
            "upper_bound": None,
            "note": "Insufficient sample size (<4) for IQR outlier detection.",
        }
    vals = sorted(v for _, v in pairs)
    q1 = _quantile(vals, 0.25)
    q3 = _quantile(vals, 0.75)
    if q1 is None or q3 is None:
        return {"outlier_count": 0, "outlier_unit_ids": [], "lower_bound": None, "upper_bound": None}
    iqr = q3 - q1
    if iqr <= 0:
        return {"outlier_count": 0, "outlier_unit_ids": [], "lower_bound": q1, "upper_bound": q3}
    low = round(q1 - 1.5 * iqr, 2)
    high = round(q3 + 1.5 * iqr, 2)
    flagged = [uid for uid, v in pairs if v < low or v > high]
    return {
        "outlier_count": len(flagged),
        "outlier_unit_ids": flagged,
        "lower_bound": low,
        "upper_bound": high,
    }


def _extract_year_month(val: Any) -> Optional[str]:
    if val is None:
        return None
    if isinstance(val, (datetime, date)):
        return val.strftime("%Y-%m")
    text = str(val).strip()
    if len(text) >= 7 and text[4] in ("-", "/") and text[:4].isdigit() and text[5:7].isdigit():
        month = int(text[5:7])
        if 1 <= month <= 12:
            return f"{text[:4]}-{month:02d}"
    return None


def _is_consecutive_month(prev_ym: str, curr_ym: str) -> bool:
    py, pm = int(prev_ym[:4]), int(prev_ym[5:7])
    cy, cm = int(curr_ym[:4]), int(curr_ym[5:7])
    return (cy * 12 + cm) - (py * 12 + pm) == 1


def discover_relationships(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Discover statistically grounded relationships among real-estate attributes."""
    relationships: List[Dict[str, Any]] = []

    # 1. Price vs Area Pearson correlation
    pa_pairs = [
        (p, a)
        for r in rows
        for p, a in [(_to_finite_float(r.get("price")), _to_finite_float(r.get("area_sqft")))]
        if p is not None and a is not None and p > 0 and a > 0
    ]
    if len(pa_pairs) >= 3:
        corr = _pearson_corr([p for p, _ in pa_pairs], [a for _, a in pa_pairs])
        if corr is not None:
            strength = "strong" if abs(corr) >= 0.7 else "moderate" if abs(corr) >= 0.4 else "weak"
            direction = "positive" if corr > 0 else "negative" if corr < 0 else "flat"
            relationships.append({
                "pair": "price_vs_area_sqft",
                "metric": "pearson_r",
                "value": corr,
                "sample_size": len(pa_pairs),
                "interpretation": f"{strength.capitalize()} {direction} correlation (r={corr}, n={len(pa_pairs)}).",
            })

    # 2. Locality pricing spread
    loc_prices: Dict[str, List[float]] = {}
    for r in rows:
        p = _to_finite_float(r.get("price"))
        loc = str(r.get("locality") or "").strip()
        if p is not None and p > 0 and loc and loc.lower() != "unknown":
            loc_prices.setdefault(loc, []).append(p)
    if len(loc_prices) >= 2:
        avgs = {k: round(mean(v), 2) for k, v in loc_prices.items()}
        hi_loc = max(avgs, key=lambda k: avgs[k])
        lo_loc = min(avgs, key=lambda k: avgs[k])
        spread_pct = round(((avgs[hi_loc] - avgs[lo_loc]) / avgs[lo_loc]) * 100.0, 2) if avgs[lo_loc] > 0 else None
        relationships.append({
            "pair": "locality_vs_avg_price",
            "metric": "spread_pct",
            "value": spread_pct,
            "sample_size": sum(len(v) for v in loc_prices.values()),
            "interpretation": (
                f"Highest avg price in {hi_loc} (₹{avgs[hi_loc]:,.0f}) vs lowest in {lo_loc} (₹{avgs[lo_loc]:,.0f})."
            ),
        })

    # 3. Property type vs sell-through rate
    pt_stats: Dict[str, Dict[str, int]] = {}
    for r in rows:
        pt = str(r.get("property_type") or "").strip()
        st = str(r.get("availability_status") or "").strip().lower()
        if pt and st:
            bucket = pt_stats.setdefault(pt, {"total": 0, "sold": 0})
            bucket["total"] += 1
            if st == "sold":
                bucket["sold"] += 1
    if len(pt_stats) >= 2:
        rates = {k: round((v["sold"] / v["total"]) * 100.0, 2) for k, v in pt_stats.items() if v["total"] > 0}
        relationships.append({
            "pair": "property_type_vs_sell_through_pct",
            "metric": "sell_through_pct_by_type",
            "value": rates,
            "sample_size": sum(v["total"] for v in pt_stats.values()),
            "interpretation": "Sell-through rate comparison across property types.",
        })

    return relationships


def run_automated_eda(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Produce structured 6-category EDA across quality, univariate, bivariate, time-series, geospatial, and anomaly views."""
    if not rows:
        return {"row_count": 0, "categories": {}}

    n_rows = len(rows)
    all_cols = sorted({k for r in rows for k in r.keys()})
    missing_by_col = {c: sum(1 for r in rows if r.get(c) is None or r.get(c) == "") for c in all_cols}
    missing_pct_by_col = {c: round((cnt / n_rows) * 100.0, 2) for c, cnt in missing_by_col.items()}
    total_cells = max(1, n_rows * len(all_cols))
    completeness_pct = round(((total_cells - sum(missing_by_col.values())) / total_cells) * 100.0, 2)

    unit_ids = [str(r["unit_id"]) for r in rows if r.get("unit_id") is not None]
    duplicate_unit_ids = len(unit_ids) - len(set(unit_ids))

    prices = [p for r in rows for p in [_to_finite_float(r.get("price"))] if p is not None]
    areas = [a for r in rows for a in [_to_finite_float(r.get("area_sqft"))] if a is not None]
    psfs = [
        psf
        for r in rows
        for psf in [
            _to_finite_float(r.get("price_per_sqft"))
            if r.get("price_per_sqft") is not None
            else (
                _to_finite_float(r.get("price")) / _to_finite_float(r.get("area_sqft"))
                if (_to_finite_float(r.get("price")) is not None and (_to_finite_float(r.get("area_sqft")) or 0) > 0)
                else None
            )
        ]
        if psf is not None
    ]

    price_pairs = [
        (str(r.get("unit_id") or f"row_{i}"), p)
        for i, r in enumerate(rows)
        for p in [_to_finite_float(r.get("price"))]
        if p is not None and p > 0
    ]
    psf_pairs = [
        (str(r.get("unit_id") or f"row_{i}"), psf)
        for i, r in enumerate(rows)
        for psf in [
            _to_finite_float(r.get("price_per_sqft"))
            if r.get("price_per_sqft") is not None
            else (
                _to_finite_float(r.get("price")) / _to_finite_float(r.get("area_sqft"))
                if (_to_finite_float(r.get("price")) is not None and (_to_finite_float(r.get("area_sqft")) or 0) > 0)
                else None
            )
        ]
        if psf is not None and psf > 0
    ]

    # Univariate category breakdowns
    status_counts: Dict[str, int] = {}
    type_counts: Dict[str, int] = {}
    for r in rows:
        st = str(r.get("availability_status") or "Unknown").strip()
        status_counts[st] = status_counts.get(st, 0) + 1
        pt = str(r.get("property_type") or "Unknown").strip()
        type_counts[pt] = type_counts.get(pt, 0) + 1

    # Geospatial locality rollup
    localities: Dict[str, int] = {}
    locality_stats: Dict[str, Dict[str, Any]] = {}
    coords: List[Tuple[float, float]] = []
    for r in rows:
        loc = str(r.get("locality") or "Unknown")
        localities[loc] = localities.get(loc, 0) + 1
        ls = locality_stats.setdefault(loc, {"count": 0, "unsold": 0, "prices": [], "psfs": []})
        ls["count"] += 1
        if str(r.get("availability_status") or "").strip().lower() in ("available", "reserved"):
            ls["unsold"] += 1
        p = _to_finite_float(r.get("price"))
        a = _to_finite_float(r.get("area_sqft"))
        if p is not None and p > 0:
            ls["prices"].append(p)
        if p is not None and a is not None and p > 0 and a > 0:
            ls["psfs"].append(p / a)
        lat = _to_finite_float(r.get("latitude") or r.get("lat"))
        lon = _to_finite_float(r.get("longitude") or r.get("lon"))
        if lat is not None and lon is not None:
            coords.append((lat, lon))

    locality_avg_price = {
        loc: round(mean(v["prices"]), 2) for loc, v in locality_stats.items() if v["prices"]
    }
    locality_avg_psf = {
        loc: round(mean(v["psfs"]), 2) for loc, v in locality_stats.items() if v["psfs"]
    }
    locality_unsold = {loc: v["unsold"] for loc, v in locality_stats.items()}

    # Bivariate relationships
    pa_xs: List[float] = []
    pa_ys: List[float] = []
    developer_inventory: Dict[str, Dict[str, int]] = {}
    type_status_crosstab: Dict[str, Dict[str, int]] = {}
    for r in rows:
        p = _to_finite_float(r.get("price"))
        a = _to_finite_float(r.get("area_sqft"))
        if p is not None and a is not None:
            pa_xs.append(p)
            pa_ys.append(a)
        dev = str(r.get("developer") or "").strip()
        if dev:
            di = developer_inventory.setdefault(dev, {"total": 0, "available": 0, "sold": 0})
            di["total"] += 1
            st_low = str(r.get("availability_status") or "").strip().lower()
            if st_low == "available":
                di["available"] += 1
            elif st_low == "sold":
                di["sold"] += 1
        pt = str(r.get("property_type") or "Unknown").strip()
        st = str(r.get("availability_status") or "Unknown").strip()
        tb = type_status_crosstab.setdefault(pt, {})
        tb[st] = tb.get(st, 0) + 1

    # Time-series rollup with strict consecutive-month MoM guard
    monthly: Dict[str, List[float]] = {}
    sold_months_obs: List[str] = []
    dated_records = 0
    for r in rows:
        date_val = r.get("transaction_date") or r.get("launch_date")
        if date_val:
            dated_records += 1
            ym = _extract_year_month(date_val)
            if ym:
                p = _to_finite_float(r.get("price"))
                monthly.setdefault(ym, [])
                if p is not None and p > 0:
                    monthly[ym].append(p)
                if r.get("transaction_date") and str(r.get("availability_status") or "").strip().lower() == "sold":
                    sold_months_obs.append(ym)

    months_sorted = sorted(monthly.keys())
    monthly_counts = {m: len(monthly[m]) for m in months_sorted}
    monthly_avg_price = {m: round(mean(monthly[m]), 2) for m in months_sorted if monthly[m]}
    observed_velocity: Optional[float] = None
    if sold_months_obs:
        sm = sorted(sold_months_obs)
        span = max(1, (int(sm[-1][:4]) * 12 + int(sm[-1][5:7])) - (int(sm[0][:4]) * 12 + int(sm[0][5:7])) + 1)
        observed_velocity = round(len(sold_months_obs) / span, 4)
    mom_price_change_pct: Optional[float] = None
    missing_intermediate_months = False
    if len(months_sorted) >= 2:
        prev_m, curr_m = months_sorted[-2], months_sorted[-1]
        if _is_consecutive_month(prev_m, curr_m):
            pv = monthly_avg_price.get(prev_m)
            cv = monthly_avg_price.get(curr_m)
            if pv and cv and pv > 0:
                mom_price_change_pct = round(((cv - pv) / pv) * 100.0, 2)
        else:
            missing_intermediate_months = True

    relationships = discover_relationships(rows)

    return {
        "row_count": n_rows,
        "categories": {
            "data_quality": {
                "missing_price_count": sum(1 for r in rows if r.get("price") is None),
                "missing_area_count": sum(1 for r in rows if r.get("area_sqft") is None),
                "missing_pct_by_column": missing_pct_by_col,
                "duplicate_unit_id_count": duplicate_unit_ids,
                "completeness_pct": completeness_pct,
                "unique_counts": {c: len({str(r.get(c)) for r in rows if r.get(c) is not None}) for c in all_cols},
            },
            "univariate": {
                "avg_price": round(mean(prices), 2) if prices else None,
                "median_price": round(median(prices), 2) if prices else None,
                "avg_area_sqft": round(mean(areas), 2) if areas else None,
                "price_distribution": _numeric_summary(prices),
                "area_distribution": _numeric_summary(areas),
                "price_per_sqft_distribution": _numeric_summary(psfs),
                "status_counts": status_counts,
                "property_type_counts": type_counts,
            },
            "geospatial": {
                "locality_counts": localities,
                "locality_avg_price": locality_avg_price,
                "locality_avg_price_per_sqft": locality_avg_psf,
                "locality_unsold_counts": locality_unsold,
                "coordinates_available": len(coords),
            },
            "bivariate": {
                "price_vs_area_pairs": len(pa_xs),
                "price_vs_area_corr": _pearson_corr(pa_xs, pa_ys),
                "spearman_price_area_corr": _spearman_corr(pa_xs, pa_ys),
                "price_vs_area_slope_inr_per_sqft": _ols_slope(pa_ys, pa_xs),
                "property_type_status_crosstab": type_status_crosstab,
                "developer_inventory": developer_inventory,
                "key_relationships": relationships,
            },
            "time_series": {
                "dated_records": dated_records,
                "months_observed": months_sorted,
                "monthly_counts": monthly_counts,
                "monthly_avg_price": monthly_avg_price,
                "observed_monthly_sales_velocity": observed_velocity,
                "mom_price_change_pct": mom_price_change_pct,
                "missing_intermediate_months": missing_intermediate_months,
            },
            "anomaly": {
                "non_positive_price_count": sum(1 for p in prices if p <= 0),
                "non_positive_area_count": sum(1 for a in areas if a <= 0),
                "price_iqr_outliers": _iqr_outliers(price_pairs),
                "price_per_sqft_iqr_outliers": _iqr_outliers(psf_pairs),
            },
        },
    }


def generate_eda_report(
    rows: List[Dict[str, Any]],
    dataset_id: str = "unknown",
    feature_validation: Optional[FeatureValidationReport] = None,
    leakage_report: Optional[LeakageReport] = None,
) -> EDAReport:
    """Generate a structured and Markdown EDA report including relationships, validation, and limitations."""
    eda = run_automated_eda(rows)
    relationships = eda.get("categories", {}).get("bivariate", {}).get("key_relationships", [])
    limitations: List[str] = []

    if len(rows) < 10:
        limitations.append(f"Small sample size ({len(rows)} rows); correlations and outlier bounds may be unstable.")
    ts = eda.get("categories", {}).get("time_series", {})
    if ts.get("dated_records", 0) == 0:
        limitations.append("No transaction_date or launch_date records available for trend analysis.")
    elif ts.get("missing_intermediate_months"):
        limitations.append("Non-consecutive monthly periods detected; MoM change withheld to avoid misleading comparisons.")
    geo = eda.get("categories", {}).get("geospatial", {})
    if geo.get("coordinates_available", 0) == 0:
        limitations.append("No latitude/longitude coordinates available; geospatial analysis limited to locality names.")
    if feature_validation and not feature_validation.passed:
        limitations.append(f"Feature validation reported {len(feature_validation.issues)} issue(s).")
    if leakage_report and not leakage_report.is_leakage_free:
        limitations.append(f"Leakage guard flagged feature(s): {leakage_report.flagged_features}.")

    uni = eda.get("categories", {}).get("univariate", {})
    dq = eda.get("categories", {}).get("data_quality", {})
    lines = [
        f"# Automated EDA Report — {dataset_id}",
        "",
        f"- **Rows:** {eda.get('row_count', 0)}",
        f"- **Completeness:** {dq.get('completeness_pct', 0)}%",
        f"- **Average Price:** {uni.get('avg_price')}",
        f"- **Median Price:** {uni.get('median_price')}",
        f"- **Average Area (sqft):** {uni.get('avg_area_sqft')}",
        "",
        "## Discovered Relationships",
    ]
    if relationships:
        for rel in relationships:
            lines.append(f"- **{rel['pair']}**: {rel['interpretation']}")
    else:
        lines.append("- None with sufficient sample size.")
    if limitations:
        lines.append("")
        lines.append("## Limitations")
        for lim in limitations:
            lines.append(f"- {lim}")

    return EDAReport(
        dataset_id=dataset_id,
        row_count=eda.get("row_count", 0),
        eda=eda,
        discovered_relationships=relationships,
        feature_validation=feature_validation.model_dump() if feature_validation else None,
        leakage_report=leakage_report.model_dump() if leakage_report else None,
        limitations=limitations,
        markdown_report="\n".join(lines),
    )


def build_analysis_ready_dataset(
    rows: List[Dict[str, Any]],
    dataset_id: str = "unknown",
    target_column: Optional[str] = None,
    reference_rows: Optional[Sequence[Dict[str, Any]]] = None,
    reference_date: Optional[date] = None,
) -> AnalysisReadyResult:
    """Phase 15 end-to-end entrypoint: engineer features, validate, guard leakage, and build EDA report."""
    enriched = engineer_features(
        rows,
        reference_date=reference_date,
        reference_rows=reference_rows,
    )
    fval = validate_features(enriched)
    leak_rep = (
        check_feature_leakage(
            feature_names=fval.validated_features,
            target_column=target_column,
            rows=enriched,
        )
        if target_column
        else None
    )
    report = generate_eda_report(
        enriched,
        dataset_id=dataset_id,
        feature_validation=fval,
        leakage_report=leak_rep,
    )
    return AnalysisReadyResult(
        rows=enriched,
        feature_validation=fval,
        leakage_report=leak_rep,
        eda_report=report,
    )
