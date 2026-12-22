"""Phase 14: 3-Level Intelligent Data Cleaning & Quality Pipeline with SHA-256 Provenance."""

import hashlib
import json
import math
import re
from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field

from profiling.normalizers import normalize_locality, parse_area_sqft, parse_price_to_inr

STATUS_MAP = {
    "available": "Available",
    "avail": "Available",
    "sold": "Sold",
    "booked": "Sold",
    "reserved": "Reserved",
    "blocked": "Blocked",
}

PROPERTY_TYPE_MAP = {
    "res": "Residential",
    "residential": "Residential",
    "apt": "Residential",
    "apartment": "Residential",
    "comm": "Commercial",
    "commercial": "Commercial",
    "office": "Commercial",
    "retail": "Commercial",
}

_AMBIGUOUS_SLASH_DATE = re.compile(r"^\d{1,2}/\d{1,2}/\d{2,4}$")
_NON_INR_CURRENCY = re.compile(r"(\$|€|£|\bUSD\b|\bEUR\b|\bGBP\b)", re.IGNORECASE)

SAFE_CLEANING_STRATEGIES = (
    "contract_validation_and_quarantine",
    "drop_incomplete",
    "impute_cohort",
)
MIN_COHORT_SIZE_FOR_IMPUTATION = 3


class CleaningResult(BaseModel):
    raw_count: int
    strategy_executed: str = "contract_validation_and_quarantine"
    cleaned_rows: List[Dict[str, Any]] = Field(default_factory=list)
    quarantined_rows: List[Dict[str, Any]] = Field(default_factory=list)
    transformation_log: List[Dict[str, Any]] = Field(default_factory=list)
    suggested_fixes: List[Dict[str, Any]] = Field(default_factory=list)
    quality_summary: Dict[str, Any] = Field(default_factory=dict)
    dataset_checksum: str = ""


def _compute_checksum(
    rows: List[Dict[str, Any]],
    transformation_log: Optional[List[Dict[str, Any]]] = None,
    quarantined_rows: Optional[List[Dict[str, Any]]] = None,
) -> str:
    payload = {
        "cleaned_rows": rows,
        "transformation_log": transformation_log or [],
        "quarantined_rows": quarantined_rows or [],
    }
    canonical = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


def _detect_price_outliers(rows: List[Dict[str, Any]]) -> List[Tuple[str, float]]:
    pairs: List[Tuple[str, float]] = []
    for idx, r in enumerate(rows):
        p = r.get("price")
        if isinstance(p, (int, float)) and math.isfinite(p) and p > 0:
            pairs.append((str(r.get("unit_id") or f"row_{idx}"), float(p)))
    if len(pairs) < 4:
        return []
    vals = sorted(v for _, v in pairs)
    q1 = vals[len(vals) // 4]
    q3 = vals[(3 * len(vals)) // 4]
    iqr = q3 - q1
    if iqr <= 0:
        return []
    low, high = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    return [(uid, v) for uid, v in pairs if v < low or v > high]


def run_cleaning_pipeline(
    raw_rows: List[Dict[str, Any]],
    strategy: str = "contract_validation_and_quarantine",
) -> CleaningResult:
    """Execute Level 1 (safe auto), strategy-specific Level 2 action, and Level 3 (quarantine) without mutating raw_rows."""
    if strategy not in SAFE_CLEANING_STRATEGIES:
        raise ValueError(
            f"Unsupported cleaning strategy '{strategy}'. Allowed: {list(SAFE_CLEANING_STRATEGIES)}."
        )
    cleaned: List[Dict[str, Any]] = []
    quarantined: List[Dict[str, Any]] = []
    tlog: List[Dict[str, Any]] = []
    suggestions: List[Dict[str, Any]] = []
    seen_records: Dict[str, Dict[str, Any]] = {}
    exact_dups = 0
    conflicting_dups = 0

    def _add_suggestion(item: Dict[str, Any]) -> None:
        item_with_meta = {"fix_id": f"fix_{len(suggestions) + 1:04d}", "status": "pending", **item}
        suggestions.append(item_with_meta)

    for idx, row in enumerate(raw_rows):
        out = {k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
        uid = str(out.get("unit_id") or f"row_{idx}")

        # Level 1: Safe canonical normalizations
        if "availability_status" in out and isinstance(out["availability_status"], str):
            raw_st = row.get("availability_status")
            low_st = out["availability_status"].lower()
            if low_st in STATUS_MAP:
                norm_status = STATUS_MAP[low_st]
                if norm_status != raw_st:
                    tlog.append({"unit_id": uid, "level": 1, "field": "availability_status", "from": raw_st, "to": norm_status})
                out["availability_status"] = norm_status
            elif out["availability_status"]:
                _add_suggestion({
                    "unit_id": uid,
                    "level": 2,
                    "issue": "unknown_availability_status",
                    "value": raw_st,
                    "suggestion": "map_to_canonical_status",
                })

        if "property_type" in out and isinstance(out["property_type"], str) and out["property_type"]:
            raw_pt = row.get("property_type")
            norm_pt = PROPERTY_TYPE_MAP.get(out["property_type"].lower(), out["property_type"])
            if norm_pt != raw_pt:
                tlog.append({"unit_id": uid, "level": 1, "field": "property_type", "from": raw_pt, "to": norm_pt})
            out["property_type"] = norm_pt

        if "locality" in out and isinstance(out["locality"], str) and out["locality"]:
            raw_loc = row.get("locality")
            norm_loc = normalize_locality(out["locality"])
            if norm_loc != raw_loc:
                tlog.append({"unit_id": uid, "level": 1, "field": "locality", "from": raw_loc, "to": norm_loc})
            out["locality"] = norm_loc

        unparseable_price = False
        non_inr_price = False
        if out.get("price") is not None and not isinstance(out["price"], (int, float)):
            raw_p = out["price"]
            if _NON_INR_CURRENCY.search(str(raw_p)):
                non_inr_price = True
            else:
                parsed_p = parse_price_to_inr(raw_p)
                if parsed_p is not None and math.isfinite(parsed_p):
                    tlog.append({"unit_id": uid, "level": 1, "field": "price", "from": raw_p, "to": parsed_p})
                    out["price"] = parsed_p
                elif str(raw_p).strip().lower() not in ("", "none", "null", "na", "price on request"):
                    unparseable_price = True
                else:
                    out["price"] = None

        unparseable_area = False
        if out.get("area_sqft") is not None and not isinstance(out["area_sqft"], (int, float)):
            raw_a = out["area_sqft"]
            parsed_a = parse_area_sqft(raw_a)
            if parsed_a is not None and math.isfinite(parsed_a):
                tlog.append({"unit_id": uid, "level": 1, "field": "area_sqft", "from": raw_a, "to": parsed_a})
                out["area_sqft"] = parsed_a
            elif str(raw_a).strip().lower() not in ("", "none", "null", "na"):
                unparseable_area = True
            else:
                out["area_sqft"] = None

        # Level 3: Quarantine invalid, non-INR, non-finite, unparseable, or contradictory records
        price_val = out.get("price")
        area_val = out.get("area_sqft")
        if non_inr_price:
            quarantined.append({"unit_id": uid, "level": 3, "reason": "Non-INR currency not permitted without FX conversion", "row": dict(row)})
            continue
        if unparseable_price:
            quarantined.append({"unit_id": uid, "level": 3, "reason": "Unparseable price value", "row": dict(row)})
            continue
        if unparseable_area:
            quarantined.append({"unit_id": uid, "level": 3, "reason": "Unparseable area_sqft value", "row": dict(row)})
            continue
        if (isinstance(price_val, (int, float)) and (not math.isfinite(price_val) or price_val <= 0)) or (
            isinstance(area_val, (int, float)) and (not math.isfinite(area_val) or area_val <= 0)
        ):
            quarantined.append({"unit_id": uid, "level": 3, "reason": "Non-positive or non-finite price or area_sqft", "row": dict(row)})
            continue

        avail_u = out.get("available_units")
        total_u = out.get("total_units")
        if (isinstance(avail_u, (int, float)) and avail_u < 0) or (isinstance(total_u, (int, float)) and total_u < 0):
            quarantined.append({"unit_id": uid, "level": 3, "reason": "Negative available_units or total_units", "row": dict(row)})
            continue
        if isinstance(avail_u, (int, float)) and isinstance(total_u, (int, float)) and avail_u > total_u:
            quarantined.append({"unit_id": uid, "level": 3, "reason": "Logical contradiction: available_units > total_units", "row": dict(row)})
            continue

        # Level 2: Suggested fixes (missing values, ambiguous dates, exact vs conflicting duplicates)
        if price_val is None:
            _add_suggestion({"unit_id": uid, "level": 2, "issue": "missing_price", "suggestion": "preserve_and_exclude"})
        if area_val is None and "area_sqft" in out:
            _add_suggestion({"unit_id": uid, "level": 2, "issue": "missing_area", "suggestion": "flag_for_review"})
        for dcol in ("transaction_date", "launch_date", "possession_date"):
            dv = out.get(dcol)
            if isinstance(dv, str) and _AMBIGUOUS_SLASH_DATE.match(dv):
                _add_suggestion({"unit_id": uid, "level": 2, "issue": "ambiguous_date_format", "field": dcol, "value": dv, "suggestion": "confirm_day_month_order"})

        if uid in seen_records:
            if seen_records[uid] == out:
                exact_dups += 1
                _add_suggestion({"unit_id": uid, "level": 2, "issue": "duplicate_unit_id", "detail": "exact_duplicate", "suggestion": "safe_deduplicate"})
            else:
                conflicting_dups += 1
                _add_suggestion({"unit_id": uid, "level": 2, "issue": "duplicate_unit_id", "detail": "conflicting_values", "suggestion": "human_reconciliation_required"})
        else:
            seen_records[uid] = out

        cleaned.append(out)

    # Execute the selected Level 2 cleaning strategy deterministically
    dropped_incomplete_count = 0
    imputed_count = 0
    if strategy == "drop_incomplete":
        kept: List[Dict[str, Any]] = []
        for row in cleaned:
            missing_price = row.get("price") is None
            missing_area = "area_sqft" in row and row.get("area_sqft") is None
            if missing_price or missing_area:
                dropped_incomplete_count += 1
                uid = str(row.get("unit_id") or "unknown")
                quarantined.append({
                    "unit_id": uid,
                    "level": 2,
                    "reason": "Dropped by drop_incomplete strategy (missing price or area_sqft)",
                    "row": dict(row),
                })
                tlog.append({"unit_id": uid, "level": 2, "field": "row", "action": "drop_incomplete"})
            else:
                kept.append(row)
        cleaned = kept
    elif strategy == "impute_cohort":
        from statistics import median as _median
        cohort_prices: Dict[Tuple[str, str], List[float]] = {}
        for row in cleaned:
            p = row.get("price")
            if isinstance(p, (int, float)) and math.isfinite(p) and p > 0:
                key = (
                    str(row.get("locality") or "").strip().lower(),
                    str(row.get("property_type") or "").strip().lower(),
                )
                cohort_prices.setdefault(key, []).append(float(p))
        for row in cleaned:
            if row.get("price") is None:
                key = (
                    str(row.get("locality") or "").strip().lower(),
                    str(row.get("property_type") or "").strip().lower(),
                )
                cohort = cohort_prices.get(key, [])
                if len(cohort) >= MIN_COHORT_SIZE_FOR_IMPUTATION:
                    med_val = round(_median(cohort), 2)
                    uid = str(row.get("unit_id") or "unknown")
                    row["price"] = med_val
                    row["price_imputed"] = True
                    imputed_count += 1
                    tlog.append({
                        "unit_id": uid,
                        "level": 2,
                        "field": "price",
                        "from": None,
                        "to": med_val,
                        "action": "impute_cohort",
                        "cohort": key,
                        "cohort_size": len(cohort),
                    })

    # Level 2: Flag statistical outliers for investigation (never auto-delete)
    outliers = _detect_price_outliers(cleaned)
    for uid, val in outliers:
        _add_suggestion({"unit_id": uid, "level": 2, "issue": "price_outlier", "value": val, "suggestion": "investigate_before_exclusion"})

    quality_summary = {
        "strategy_executed": strategy,
        "raw_count": len(raw_rows),
        "cleaned_count": len(cleaned),
        "quarantined_count": len(quarantined),
        "dropped_incomplete_count": dropped_incomplete_count,
        "imputed_count": imputed_count,
        "transformation_count": len(tlog),
        "exact_duplicates": exact_dups,
        "conflicting_duplicates": conflicting_dups,
        "missing_price_count": sum(1 for r in cleaned if r.get("price") is None),
        "outlier_count": len(outliers),
    }

    return CleaningResult(
        raw_count=len(raw_rows),
        strategy_executed=strategy,
        cleaned_rows=cleaned,
        quarantined_rows=quarantined,
        transformation_log=tlog,
        suggested_fixes=suggestions,
        quality_summary=quality_summary,
        dataset_checksum=_compute_checksum(cleaned, tlog, quarantined),
    )
