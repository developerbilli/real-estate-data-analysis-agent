"""Phase 14: 3-Level Intelligent Data Cleaning Pipeline with Provenance."""

from typing import Any, Dict, List
from pydantic import BaseModel, Field

from profiling.normalizers import parse_area_sqft, parse_price_to_inr


class CleaningResult(BaseModel):
    raw_count: int
    cleaned_rows: List[Dict[str, Any]] = Field(default_factory=list)
    quarantined_rows: List[Dict[str, Any]] = Field(default_factory=list)
    transformation_log: List[Dict[str, Any]] = Field(default_factory=list)
    suggested_fixes: List[Dict[str, Any]] = Field(default_factory=list)


def run_cleaning_pipeline(raw_rows: List[Dict[str, Any]]) -> CleaningResult:
    """Execute Level 1 (safe auto), Level 2 (suggested), and Level 3 (quarantine) without mutating raw_rows."""
    cleaned: List[Dict[str, Any]] = []
    quarantined: List[Dict[str, Any]] = []
    tlog: List[Dict[str, Any]] = []
    suggestions: List[Dict[str, Any]] = []
    seen_ids = set()

    for idx, row in enumerate(raw_rows):
        out = {k: (v.strip() if isinstance(v, str) else v) for k, v in row.items()}
        uid = str(out.get("unit_id") or f"row_{idx}")

        # Level 1: Safe normalization
        if "availability_status" in out and isinstance(out["availability_status"], str):
            norm_status = out["availability_status"].strip().capitalize()
            if norm_status != row.get("availability_status"):
                tlog.append({"unit_id": uid, "level": 1, "field": "availability_status", "from": row.get("availability_status"), "to": norm_status})
            out["availability_status"] = norm_status

        if out.get("price") is not None and not isinstance(out["price"], (int, float)):
            parsed_p = parse_price_to_inr(out["price"])
            if parsed_p is not None:
                tlog.append({"unit_id": uid, "level": 1, "field": "price", "from": out["price"], "to": parsed_p})
                out["price"] = parsed_p

        if out.get("area_sqft") is not None and not isinstance(out["area_sqft"], (int, float)):
            parsed_a = parse_area_sqft(out["area_sqft"])
            if parsed_a is not None:
                tlog.append({"unit_id": uid, "level": 1, "field": "area_sqft", "from": out["area_sqft"], "to": parsed_a})
                out["area_sqft"] = parsed_a

        # Level 3: Quarantine invalid/negative values
        price_val = out.get("price")
        area_val = out.get("area_sqft")
        if (isinstance(price_val, (int, float)) and price_val <= 0) or (isinstance(area_val, (int, float)) and area_val <= 0):
            quarantined.append({"unit_id": uid, "reason": "Non-positive price or area_sqft", "row": dict(row)})
            continue

        # Level 2: Suggested fixes for missing values or duplicates
        if price_val is None:
            suggestions.append({"unit_id": uid, "level": 2, "issue": "missing_price", "suggestion": "preserve_and_exclude"})
        if uid in seen_ids:
            suggestions.append({"unit_id": uid, "level": 2, "issue": "duplicate_unit_id", "suggestion": "review_or_reconcile"})
        seen_ids.add(uid)

        cleaned.append(out)

    return CleaningResult(
        raw_count=len(raw_rows),
        cleaned_rows=cleaned,
        quarantined_rows=quarantined,
        transformation_log=tlog,
        suggested_fixes=suggestions,
    )
