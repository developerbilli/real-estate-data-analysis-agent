"""Phase 15: Formal Feature Registry, Business-Aware Engineering, Validation & Leakage Prevention."""

import math
from datetime import date, datetime
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field


class FeatureDefinition(BaseModel):
    name: str
    definition: str
    formula: str
    required_columns: List[str]
    data_type: str = "float"  # float | int | category
    unit: str
    dependencies: List[str] = Field(default_factory=list)
    validation_rules: List[str] = Field(default_factory=list)
    version: str = "1.0"
    business_interpretation: str
    allowed_at_prediction: bool = True


class FeatureValidationIssue(BaseModel):
    feature: str
    row_index: Optional[int] = None
    unit_id: Optional[str] = None
    severity: str = "error"  # error | warning
    message: str


class FeatureValidationReport(BaseModel):
    passed: bool
    row_count: int
    validated_features: List[str] = Field(default_factory=list)
    missing_rates: Dict[str, float] = Field(default_factory=dict)
    issues: List[FeatureValidationIssue] = Field(default_factory=list)


class LeakageIssue(BaseModel):
    feature: str
    leakage_type: str  # direct_target | formula_dependency | statistical_proxy | temporal_overlap
    detail: str


class LeakageReport(BaseModel):
    is_leakage_free: bool
    target_column: Optional[str] = None
    checked_features: List[str] = Field(default_factory=list)
    safe_features: List[str] = Field(default_factory=list)
    flagged_features: List[str] = Field(default_factory=list)
    issues: List[LeakageIssue] = Field(default_factory=list)


DEFAULT_PRICE_THRESHOLDS: Dict[str, float] = {
    "budget_max": 5_000_000.0,      # < ₹50 lakh
    "mid_range_max": 15_000_000.0,  # ₹50 lakh – ₹1.5 crore
}

VALID_PRICE_SEGMENTS = {"Budget", "Mid-range", "Premium"}
VALID_COMPLETION_RISK_LEVELS = {"low", "medium", "high", "completed", "unknown"}

FEATURE_REGISTRY: Dict[str, FeatureDefinition] = {
    "price_per_sqft": FeatureDefinition(
        name="price_per_sqft",
        definition="Unit price divided by area in square feet.",
        formula="price / area_sqft",
        required_columns=["price", "area_sqft"],
        data_type="float",
        unit="INR/sqft",
        dependencies=["price", "area_sqft"],
        validation_rules=["finite", "non_negative"],
        version="1.1",
        business_interpretation="Standardizes property valuation across different unit sizes.",
    ),
    "inventory_ratio": FeatureDefinition(
        name="inventory_ratio",
        definition="Percentage of total project units currently available.",
        formula="(available_units / total_units) * 100",
        required_columns=["available_units", "total_units"],
        data_type="float",
        unit="%",
        dependencies=["available_units", "total_units"],
        validation_rules=["finite", "range_0_to_100"],
        version="1.1",
        business_interpretation="Measures remaining unsold supply pressure.",
    ),
    "sold_units": FeatureDefinition(
        name="sold_units",
        definition="Derived sold unit count from total minus available units.",
        formula="total_units - available_units",
        required_columns=["total_units", "available_units"],
        data_type="int",
        unit="units",
        dependencies=["total_units", "available_units"],
        validation_rules=["finite", "non_negative"],
        version="1.0",
        business_interpretation="Tracks cumulative unit absorption when explicit sold counts are absent.",
    ),
    "inventory_pressure": FeatureDefinition(
        name="inventory_pressure",
        definition="Estimated months of remaining available inventory at current sales velocity.",
        formula="available_units / monthly_sales_velocity",
        required_columns=["available_units", "monthly_sales_velocity"],
        data_type="float",
        unit="months",
        dependencies=["available_units", "monthly_sales_velocity"],
        validation_rules=["finite", "non_negative"],
        version="1.0",
        business_interpretation="Highlights slow-moving supply; higher values indicate absorption risk.",
    ),
    "price_segment": FeatureDefinition(
        name="price_segment",
        definition="Market tier classification based on INR price.",
        formula="Budget (<50L), Mid-range (50L-1.5Cr), Premium (>1.5Cr)",
        required_columns=["price"],
        data_type="category",
        unit="category",
        dependencies=["price"],
        validation_rules=["allowed_price_segment"],
        version="1.1",
        business_interpretation="Enables segment-level demand and pricing analysis.",
    ),
    "project_age_months": FeatureDefinition(
        name="project_age_months",
        definition="Elapsed months since project launch date relative to reference date.",
        formula="(reference_date - launch_date) in months",
        required_columns=["launch_date"],
        data_type="float",
        unit="months",
        dependencies=["launch_date"],
        validation_rules=["finite", "non_negative"],
        version="1.0",
        business_interpretation="Distinguishes newly launched inventory from ageing unsold stock.",
    ),
    "locality_price_deviation_pct": FeatureDefinition(
        name="locality_price_deviation_pct",
        definition="Percentage deviation of unit price_per_sqft from its comparable locality average.",
        formula="((price_per_sqft - locality_avg_psf) / locality_avg_psf) * 100",
        required_columns=["price_per_sqft", "locality"],
        data_type="float",
        unit="%",
        dependencies=["price_per_sqft", "locality"],
        validation_rules=["finite"],
        version="1.0",
        business_interpretation="Flags over-priced or under-valued properties relative to local peers.",
    ),
    "completion_risk_level": FeatureDefinition(
        name="completion_risk_level",
        definition="Delivery-risk tier derived from construction status and months to expected completion.",
        formula="completed | high (overdue or <=6m under construction) | medium (<=18m) | low (>18m)",
        required_columns=["project_status", "expected_completion"],
        data_type="category",
        unit="category",
        dependencies=["project_status", "expected_completion"],
        validation_rules=["allowed_completion_risk_level"],
        version="1.0",
        business_interpretation="Supports developer delivery-risk monitoring for under-construction projects.",
    ),
}


def _to_finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _parse_date_safe(val: Any) -> Optional[date]:
    """Parse unambiguous date values; return None when missing or ambiguous."""
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    text = str(val).strip()
    if not text:
        return None
    for fmt in ("%Y-%m-%d", "%Y-%m", "%Y/%m/%d", "%d-%m-%Y"):
        try:
            dt = datetime.strptime(text[:10] if fmt != "%Y-%m" else text[:7], fmt)
            return dt.date()
        except ValueError:
            continue
    return None


def _months_between(start: date, end: date) -> float:
    return (end.year - start.year) * 12 + (end.month - start.month) + (end.day - start.day) / 30.44


def _compute_locality_avg_psf(rows: Sequence[Dict[str, Any]]) -> Dict[str, float]:
    buckets: Dict[str, List[float]] = {}
    for row in rows:
        loc = str(row.get("locality") or "").strip().lower()
        if not loc:
            continue
        psf = _to_finite_float(row.get("price_per_sqft"))
        if psf is None:
            price = _to_finite_float(row.get("price"))
            area = _to_finite_float(row.get("area_sqft"))
            if price is not None and area is not None and price >= 0 and area > 0:
                psf = price / area
        if psf is not None and psf > 0:
            buckets.setdefault(loc, []).append(psf)
    return {loc: mean(vals) for loc, vals in buckets.items() if vals}


def _classify_completion_risk(status_val: Any, expected_val: Any, ref_date: date) -> Optional[str]:
    if status_val is None and expected_val is None:
        return None
    status = str(status_val or "").strip().lower()
    if status in ("completed", "ready", "ready to move", "delivered"):
        return "completed"
    exp_date = _parse_date_safe(expected_val)
    if exp_date is None:
        return "unknown"
    months_left = _months_between(ref_date, exp_date)
    if months_left <= 6.0:
        return "high"
    if months_left <= 18.0:
        return "medium"
    return "low"


def engineer_features(
    rows: List[Dict[str, Any]],
    reference_date: Optional[date] = None,
    reference_rows: Optional[Sequence[Dict[str, Any]]] = None,
    price_thresholds: Optional[Dict[str, float]] = None,
) -> List[Dict[str, Any]]:
    """Apply registered deterministic feature engineering without mutating input rows.

    When `reference_rows` is provided (e.g., training split), cohort aggregates such as
    locality average price/sqft are computed strictly from `reference_rows` to prevent leakage.
    """
    ref_date = reference_date or date.today()
    thresholds = price_thresholds or DEFAULT_PRICE_THRESHOLDS
    budget_max = float(thresholds["budget_max"])
    mid_max = float(thresholds["mid_range_max"])

    # Compute locality cohort averages strictly from reference_rows when supplied
    cohort_source = reference_rows if reference_rows is not None else rows
    locality_avg_psf = _compute_locality_avg_psf(cohort_source)

    enriched: List[Dict[str, Any]] = []
    for row in rows:
        out = dict(row)
        price = _to_finite_float(row.get("price"))
        area = _to_finite_float(row.get("area_sqft"))
        avail = _to_finite_float(row.get("available_units"))
        total = _to_finite_float(row.get("total_units"))
        velocity = _to_finite_float(row.get("monthly_sales_velocity"))

        psf: Optional[float] = None
        if price is not None and area is not None and price >= 0 and area > 0:
            psf = round(price / area, 2)
            out["price_per_sqft"] = psf

        if price is not None and price >= 0:
            if price < budget_max:
                out["price_segment"] = "Budget"
            elif price <= mid_max:
                out["price_segment"] = "Mid-range"
            else:
                out["price_segment"] = "Premium"

        if avail is not None and total is not None and total > 0:
            out["inventory_ratio"] = round((avail / total) * 100.0, 2)
            if "sold_units" not in out or out["sold_units"] is None:
                derived_sold = total - avail
                if derived_sold >= 0:
                    out["sold_units"] = int(round(derived_sold))

        if avail is not None and velocity is not None and avail >= 0 and velocity > 0:
            out["inventory_pressure"] = round(avail / velocity, 2)

        launch_dt = _parse_date_safe(row.get("launch_date"))
        if launch_dt is not None:
            age_m = _months_between(launch_dt, ref_date)
            if age_m >= 0:
                out["project_age_months"] = round(age_m, 2)

        loc_key = str(row.get("locality") or "").strip().lower()
        if psf is not None and loc_key in locality_avg_psf and locality_avg_psf[loc_key] > 0:
            ref_psf = locality_avg_psf[loc_key]
            out["locality_price_deviation_pct"] = round(((psf - ref_psf) / ref_psf) * 100.0, 2)

        if "project_status" in row or "expected_completion" in row:
            comp_risk = _classify_completion_risk(row.get("project_status"), row.get("expected_completion"), ref_date)
            if comp_risk is not None:
                out["completion_risk_level"] = comp_risk

        enriched.append(out)
    return enriched


def validate_features(
    rows: List[Dict[str, Any]],
    feature_names: Optional[Sequence[str]] = None,
) -> FeatureValidationReport:
    """Validate engineered features against FEATURE_REGISTRY rules."""
    if not rows:
        return FeatureValidationReport(passed=True, row_count=0, validated_features=[])

    present_features = [
        name for name in (feature_names or list(FEATURE_REGISTRY.keys()))
        if name in FEATURE_REGISTRY and any(name in r for r in rows)
    ]
    issues: List[FeatureValidationIssue] = []
    missing_rates: Dict[str, float] = {}

    for fname in present_features:
        fdef = FEATURE_REGISTRY[fname]
        missing = 0
        for idx, row in enumerate(rows):
            val = row.get(fname)
            uid = str(row.get("unit_id") or row.get("project_id") or f"row_{idx}")
            if val is None:
                missing += 1
                continue

            if "finite" in fdef.validation_rules:
                fval = _to_finite_float(val)
                if fval is None:
                    issues.append(FeatureValidationIssue(
                        feature=fname,
                        row_index=idx,
                        unit_id=uid,
                        severity="error",
                        message=f"Feature '{fname}' has non-finite or non-numeric value: {val!r}.",
                    ))
                    continue
                if "non_negative" in fdef.validation_rules and fval < 0:
                    issues.append(FeatureValidationIssue(
                        feature=fname,
                        row_index=idx,
                        unit_id=uid,
                        severity="error",
                        message=f"Feature '{fname}' must be non-negative, got {fval}.",
                    ))
                if "range_0_to_100" in fdef.validation_rules and not (0.0 <= fval <= 100.0):
                    issues.append(FeatureValidationIssue(
                        feature=fname,
                        row_index=idx,
                        unit_id=uid,
                        severity="error",
                        message=f"Feature '{fname}' must be in [0, 100], got {fval}.",
                    ))

            if "allowed_price_segment" in fdef.validation_rules and val not in VALID_PRICE_SEGMENTS:
                issues.append(FeatureValidationIssue(
                    feature=fname,
                    row_index=idx,
                    unit_id=uid,
                    severity="error",
                    message=f"Invalid price_segment '{val}'. Expected one of {sorted(VALID_PRICE_SEGMENTS)}.",
                ))
            if "allowed_completion_risk_level" in fdef.validation_rules and val not in VALID_COMPLETION_RISK_LEVELS:
                issues.append(FeatureValidationIssue(
                    feature=fname,
                    row_index=idx,
                    unit_id=uid,
                    severity="error",
                    message=f"Invalid completion_risk_level '{val}'.",
                ))

        missing_rates[fname] = round((missing / len(rows)) * 100.0, 2)

    has_errors = any(i.severity == "error" for i in issues)
    return FeatureValidationReport(
        passed=not has_errors,
        row_count=len(rows),
        validated_features=present_features,
        missing_rates=missing_rates,
        issues=issues,
    )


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


def check_feature_leakage(
    feature_names: Sequence[str],
    target_column: str,
    rows: Optional[Sequence[Dict[str, Any]]] = None,
    train_rows: Optional[Sequence[Dict[str, Any]]] = None,
    test_rows: Optional[Sequence[Dict[str, Any]]] = None,
    time_column: Optional[str] = None,
    proxy_corr_threshold: float = 0.995,
) -> LeakageReport:
    """Detect direct target, formula-dependency, proxy-correlation, and temporal-split leakage."""
    issues: List[LeakageIssue] = []
    flagged: List[str] = []
    target_norm = target_column.strip()

    for fname in feature_names:
        if fname == target_norm:
            issues.append(LeakageIssue(
                feature=fname,
                leakage_type="direct_target",
                detail=f"Feature '{fname}' is identical to target column '{target_norm}'.",
            ))
            if fname not in flagged:
                flagged.append(fname)
            continue

        fdef = FEATURE_REGISTRY.get(fname)
        if fdef and target_norm in fdef.dependencies:
            issues.append(LeakageIssue(
                feature=fname,
                leakage_type="formula_dependency",
                detail=f"Feature '{fname}' is computed directly from target column '{target_norm}' ({fdef.formula}).",
            ))
            if fname not in flagged:
                flagged.append(fname)
            continue

        if rows is not None and len(rows) >= 5:
            pairs: List[Tuple[float, float]] = []
            for r in rows:
                fx = _to_finite_float(r.get(fname))
                ty = _to_finite_float(r.get(target_norm))
                if fx is not None and ty is not None:
                    pairs.append((fx, ty))
            if len(pairs) >= 5:
                corr = _pearson_corr([p[0] for p in pairs], [p[1] for p in pairs])
                if corr is not None and abs(corr) >= proxy_corr_threshold:
                    issues.append(LeakageIssue(
                        feature=fname,
                        leakage_type="statistical_proxy",
                        detail=f"Suspicious near-perfect correlation (r={corr}) between '{fname}' and '{target_norm}'.",
                    ))
                    if fname not in flagged:
                        flagged.append(fname)

    # Temporal split leakage guard
    if train_rows and test_rows and time_column:
        train_dates = [d for d in (_parse_date_safe(r.get(time_column)) for r in train_rows) if d is not None]
        test_dates = [d for d in (_parse_date_safe(r.get(time_column)) for r in test_rows) if d is not None]
        if train_dates and test_dates and max(train_dates) >= min(test_dates):
            issues.append(LeakageIssue(
                feature=time_column,
                leakage_type="temporal_overlap",
                detail=(
                    f"Temporal leakage detected on '{time_column}': "
                    f"train max ({max(train_dates)}) >= test min ({min(test_dates)})."
                ),
            ))
            if time_column not in flagged:
                flagged.append(time_column)

    safe = [f for f in feature_names if f not in flagged]
    return LeakageReport(
        is_leakage_free=len(issues) == 0,
        target_column=target_norm,
        checked_features=list(feature_names),
        safe_features=safe,
        flagged_features=flagged,
        issues=issues,
    )
