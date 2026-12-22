"""Phase 14: 3-Level Intelligent Data Cleaning & Quality Pipeline with SHA-256 Provenance & Fix Approval."""

import hashlib
import json
import math
import re
from statistics import median as _median
from typing import Any, Dict, List, Optional, Sequence, Tuple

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


def _is_non_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and not math.isfinite(val)


def _detect_price_outliers(rows: List[Dict[str, Any]]) -> List[Tuple[str, float]]:
    pairs: List[Tuple[str, float]] = []
    for idx, r in enumerate(rows):
        p = r.get("price")
        if isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) and p > 0:
            pairs.append((str(r.get("unit_id") or f"row_{idx}"), float(p)))
    if len(pairs) < 4:
        return []
    vals = sorted(v for _, v in pairs)
    def _q(frac: float) -> float:
        pos = (len(vals) - 1) * frac
        lo, hi = int(math.floor(pos)), int(math.ceil(pos))
        return vals[lo] + (vals[hi] - vals[lo]) * (pos - lo)
    q1 = _q(0.25)
    q3 = _q(0.75)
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

    def _log_transform(
        unit_id: str,
        row_index: int,
        level: int,
        field: str,
        old_val: Any,
        new_val: Any,
        rule: str,
        reversible: bool = True,
        extra: Optional[Dict[str, Any]] = None,
    ) -> None:
        entry: Dict[str, Any] = {
            "unit_id": unit_id,
            "row_index": row_index,
            "level": level,
            "field": field,
            "from": old_val,
            "to": new_val,
            "rule": rule,
            "reversible": reversible,
        }
        if extra:
            entry.update(extra)
        tlog.append(entry)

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
                    _log_transform(uid, idx, 1, "availability_status", raw_st, norm_status, "canonical_status_map")
                out["availability_status"] = norm_status
            elif out["availability_status"]:
                _add_suggestion({
                    "unit_id": uid,
                    "row_index": idx,
                    "level": 2,
                    "field": "availability_status",
                    "issue": "unknown_availability_status",
                    "value": raw_st,
                    "suggestion": "map_to_canonical_status",
                })

        if "property_type" in out and isinstance(out["property_type"], str) and out["property_type"]:
            raw_pt = row.get("property_type")
            norm_pt = PROPERTY_TYPE_MAP.get(out["property_type"].lower(), out["property_type"])
            if norm_pt != raw_pt:
                _log_transform(uid, idx, 1, "property_type", raw_pt, norm_pt, "canonical_property_type_map")
            out["property_type"] = norm_pt

        if "locality" in out and isinstance(out["locality"], str) and out["locality"]:
            raw_loc = row.get("locality")
            norm_loc = normalize_locality(out["locality"])
            if norm_loc != raw_loc:
                _log_transform(uid, idx, 1, "locality", raw_loc, norm_loc, "locality_alias_normalization")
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
                    _log_transform(uid, idx, 1, "price", raw_p, parsed_p, "parse_price_to_inr")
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
                _log_transform(uid, idx, 1, "area_sqft", raw_a, parsed_a, "parse_area_sqft")
                out["area_sqft"] = parsed_a
            elif str(raw_a).strip().lower() not in ("", "none", "null", "na"):
                unparseable_area = True
            else:
                out["area_sqft"] = None

        # Level 3: Quarantine invalid, non-INR, non-finite (NaN/Inf), unparseable, or contradictory records
        price_val = out.get("price")
        area_val = out.get("area_sqft")
        avail_u = out.get("available_units")
        total_u = out.get("total_units")

        if non_inr_price:
            quarantined.append({"unit_id": uid, "row_index": idx, "level": 3, "reason": "Non-INR currency not permitted without FX conversion", "row": dict(row)})
            continue
        if unparseable_price:
            quarantined.append({"unit_id": uid, "row_index": idx, "level": 3, "reason": "Unparseable price value", "row": dict(row)})
            continue
        if unparseable_area:
            quarantined.append({"unit_id": uid, "row_index": idx, "level": 3, "reason": "Unparseable area_sqft value", "row": dict(row)})
            continue
        if (
            _is_non_finite_number(price_val)
            or _is_non_finite_number(area_val)
            or _is_non_finite_number(avail_u)
            or _is_non_finite_number(total_u)
        ):
            quarantined.append({"unit_id": uid, "row_index": idx, "level": 3, "reason": "Non-finite numeric value (NaN or Infinity)", "row": dict(row)})
            continue
        if (isinstance(price_val, (int, float)) and price_val <= 0) or (
            isinstance(area_val, (int, float)) and area_val <= 0
        ):
            quarantined.append({"unit_id": uid, "row_index": idx, "level": 3, "reason": "Non-positive price or area_sqft", "row": dict(row)})
            continue
        if (isinstance(avail_u, (int, float)) and avail_u < 0) or (isinstance(total_u, (int, float)) and total_u < 0):
            quarantined.append({"unit_id": uid, "row_index": idx, "level": 3, "reason": "Negative available_units or total_units", "row": dict(row)})
            continue
        if isinstance(avail_u, (int, float)) and isinstance(total_u, (int, float)) and avail_u > total_u:
            quarantined.append({"unit_id": uid, "row_index": idx, "level": 3, "reason": "Logical contradiction: available_units > total_units", "row": dict(row)})
            continue

        # Level 2: Exact duplicate deduplication & conflicting duplicate quarantine
        if uid in seen_records:
            if seen_records[uid] == out:
                exact_dups += 1
                quarantined.append({"unit_id": uid, "row_index": idx, "level": 2, "reason": "Exact duplicate unit_id removed from cleaned output", "row": dict(row)})
                _log_transform(uid, idx, 2, "row", dict(row), None, "deduplicate_exact_unit_id", reversible=True)
                _add_suggestion({"unit_id": uid, "row_index": idx, "level": 2, "issue": "duplicate_unit_id", "detail": "exact_duplicate", "suggestion": "removed_exact_duplicate", "status": "applied"})
                continue
            conflicting_dups += 1
            quarantined.append({"unit_id": uid, "row_index": idx, "level": 2, "reason": "Conflicting duplicate unit_id quarantined for human reconciliation", "row": dict(row)})
            _log_transform(uid, idx, 2, "row", dict(row), None, "quarantine_conflicting_duplicate", reversible=True)
            _add_suggestion({"unit_id": uid, "row_index": idx, "level": 2, "issue": "duplicate_unit_id", "detail": "conflicting_values", "suggestion": "human_reconciliation_required"})
            continue
        seen_records[uid] = out

        # Level 2: Suggested fixes (missing values, ambiguous dates)
        if price_val is None:
            _add_suggestion({"unit_id": uid, "row_index": idx, "level": 2, "field": "price", "issue": "missing_price", "suggestion": "preserve_and_exclude"})
        if area_val is None and "area_sqft" in out:
            _add_suggestion({"unit_id": uid, "row_index": idx, "level": 2, "field": "area_sqft", "issue": "missing_area", "suggestion": "flag_for_review"})
        for dcol in ("transaction_date", "launch_date", "possession_date"):
            dv = out.get(dcol)
            if isinstance(dv, str) and _AMBIGUOUS_SLASH_DATE.match(dv):
                _add_suggestion({"unit_id": uid, "row_index": idx, "level": 2, "field": dcol, "issue": "ambiguous_date_format", "value": dv, "suggestion": "confirm_day_month_order"})

        cleaned.append(out)

    # Execute the selected Level 2 cleaning strategy deterministically
    dropped_incomplete_count = 0
    imputed_count = 0
    if strategy == "drop_incomplete":
        kept: List[Dict[str, Any]] = []
        for r_idx, row in enumerate(cleaned):
            missing_price = row.get("price") is None
            missing_area = "area_sqft" in row and row.get("area_sqft") is None
            if missing_price or missing_area:
                dropped_incomplete_count += 1
                uid = str(row.get("unit_id") or f"row_{r_idx}")
                quarantined.append({
                    "unit_id": uid,
                    "row_index": r_idx,
                    "level": 2,
                    "reason": "Dropped by drop_incomplete strategy (missing price or area_sqft)",
                    "row": dict(row),
                })
                _log_transform(uid, r_idx, 2, "row", dict(row), None, "drop_incomplete", reversible=True)
            else:
                kept.append(row)
        cleaned = kept
    elif strategy == "impute_cohort":
        cohort_prices: Dict[Tuple[str, str], List[float]] = {}
        for row in cleaned:
            p = row.get("price")
            if isinstance(p, (int, float)) and not isinstance(p, bool) and math.isfinite(p) and p > 0:
                key = (
                    str(row.get("locality") or "").strip().lower(),
                    str(row.get("property_type") or "").strip().lower(),
                )
                cohort_prices.setdefault(key, []).append(float(p))
        for r_idx, row in enumerate(cleaned):
            if row.get("price") is None:
                key = (
                    str(row.get("locality") or "").strip().lower(),
                    str(row.get("property_type") or "").strip().lower(),
                )
                cohort = cohort_prices.get(key, [])
                if len(cohort) >= MIN_COHORT_SIZE_FOR_IMPUTATION:
                    med_val = round(_median(cohort), 2)
                    uid = str(row.get("unit_id") or f"row_{r_idx}")
                    row["price"] = med_val
                    row["price_imputed"] = True
                    imputed_count += 1
                    _log_transform(
                        uid,
                        r_idx,
                        2,
                        "price",
                        None,
                        med_val,
                        "impute_cohort",
                        reversible=True,
                        extra={"cohort": list(key), "cohort_size": len(cohort)},
                    )

    # Level 2: Flag statistical outliers for investigation (never auto-delete)
    outliers = _detect_price_outliers(cleaned)
    for uid, val in outliers:
        _add_suggestion({"unit_id": uid, "level": 2, "field": "price", "issue": "price_outlier", "value": val, "suggestion": "investigate_before_exclusion"})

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


def apply_approved_fixes(
    result: CleaningResult,
    approved_fix_ids: Sequence[str],
    fix_values: Optional[Dict[str, Any]] = None,
    approved_by: str = "human_reviewer",
) -> CleaningResult:
    """Apply explicitly human-approved Level 2 fixes without mutating the original CleaningResult."""
    approved_set = set(approved_fix_ids)
    values = fix_values or {}
    new_rows = [dict(r) for r in result.cleaned_rows]
    new_quarantined = [dict(q) for q in result.quarantined_rows]
    new_tlog = [dict(t) for t in result.transformation_log]
    new_suggestions = [dict(s) for s in result.suggested_fixes]

    by_uid = {str(r.get("unit_id")): r for r in new_rows if r.get("unit_id") is not None}

    for fix in new_suggestions:
        fid = fix.get("fix_id")
        if fid not in approved_set or fix.get("status") != "pending":
            continue
        uid = str(fix.get("unit_id") or "")
        field = fix.get("field")
        if fid in values and field and uid in by_uid:
            old_val = by_uid[uid].get(field)
            new_val = values[fid]
            by_uid[uid][field] = new_val
            new_tlog.append({
                "unit_id": uid,
                "row_index": fix.get("row_index"),
                "level": 3,
                "field": field,
                "from": old_val,
                "to": new_val,
                "rule": f"human_approved_fix:{fid}",
                "approved_by": approved_by,
                "reversible": True,
            })
            fix["status"] = "applied"
            fix["approved_by"] = approved_by
        elif fix.get("issue") == "price_outlier" and uid in by_uid:
            # Explicit human approval to quarantine an outlier row
            row_obj = by_uid.pop(uid)
            new_rows = [r for r in new_rows if str(r.get("unit_id")) != uid]
            new_quarantined.append({
                "unit_id": uid,
                "level": 3,
                "reason": f"Quarantined by approved fix {fid}",
                "row": row_obj,
            })
            new_tlog.append({
                "unit_id": uid,
                "row_index": fix.get("row_index"),
                "level": 3,
                "field": "row",
                "from": row_obj,
                "to": None,
                "rule": f"human_approved_quarantine:{fid}",
                "approved_by": approved_by,
                "reversible": True,
            })
            fix["status"] = "applied"
            fix["approved_by"] = approved_by

    updated_summary = dict(result.quality_summary)
    updated_summary["cleaned_count"] = len(new_rows)
    updated_summary["quarantined_count"] = len(new_quarantined)
    updated_summary["transformation_count"] = len(new_tlog)
    updated_summary["applied_human_fixes"] = sum(1 for s in new_suggestions if s.get("status") == "applied")

    return CleaningResult(
        raw_count=result.raw_count,
        strategy_executed=result.strategy_executed,
        cleaned_rows=new_rows,
        quarantined_rows=new_quarantined,
        transformation_log=new_tlog,
        suggested_fixes=new_suggestions,
        quality_summary=updated_summary,
        dataset_checksum=_compute_checksum(new_rows, new_tlog, new_quarantined),
    )
