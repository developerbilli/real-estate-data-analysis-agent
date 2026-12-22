"""Real estate-specific validation rules."""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Set


@dataclass
class ValidationIssue:
    rule: str
    dataset: str
    record_id: str
    message: str
    severity: str = "error"  # error | warning


class RealEstateValidator:
    """Validates projects, units, and transactions against domain rules."""

    VALID_PROPERTY_TYPES = {"Residential", "Commercial"}
    VALID_AVAILABILITY = {"Available", "Sold", "Reserved"}

    def validate_projects(self, rows: List[Dict[str, Any]]) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []
        seen_ids: Set[str] = set()

        for idx, r in enumerate(rows, start=1):
            pid = str(r.get("project_id") or "").strip()
            if not pid:
                issues.append(ValidationIssue("missing_project_id", "projects", f"row_{idx}", "Missing project_id"))
                continue
            if pid in seen_ids:
                issues.append(ValidationIssue("duplicate_project_id", "projects", pid, f"Duplicate project_id '{pid}'"))
            seen_ids.add(pid)

            ptype = str(r.get("property_type") or "").strip()
            if ptype not in self.VALID_PROPERTY_TYPES:
                issues.append(
                    ValidationIssue("invalid_property_type", "projects", pid, f"Unknown property_type '{ptype}'")
                )

            launch = str(r.get("launch_date") or "").strip()
            poss = str(r.get("possession_date") or "").strip()
            if launch and poss and poss < launch:
                issues.append(
                    ValidationIssue(
                        "invalid_date",
                        "projects",
                        pid,
                        f"Possession date ({poss}) is before launch date ({launch})",
                    )
                )
        return issues

    def validate_units(
        self,
        rows: List[Dict[str, Any]],
        valid_project_ids: Optional[Set[str]] = None,
    ) -> List[ValidationIssue]:
        issues: List[ValidationIssue] = []
        seen_units: Set[str] = set()

        for idx, r in enumerate(rows, start=1):
            uid = str(r.get("unit_id") or "").strip()
            pid = str(r.get("project_id") or "").strip()
            if not uid:
                issues.append(ValidationIssue("missing_unit_id", "units", f"row_{idx}", "Missing unit_id"))
                continue
            if uid in seen_units:
                issues.append(ValidationIssue("duplicate_unit_id", "units", uid, f"Duplicate unit_id '{uid}'"))
            seen_units.add(uid)

            if valid_project_ids is not None and pid not in valid_project_ids:
                issues.append(
                    ValidationIssue("orphan_unit", "units", uid, f"Unit references nonexistent project_id '{pid}'")
                )

            try:
                price = float(r.get("price", 0))
                if price <= 0:
                    issues.append(ValidationIssue("invalid_price", "units", uid, f"Invalid price: {price}"))
            except (TypeError, ValueError):
                issues.append(ValidationIssue("invalid_price", "units", uid, "Non-numeric or missing price"))

            try:
                area = float(r.get("area_sqft", 0))
                if area <= 0:
                    issues.append(ValidationIssue("invalid_area", "units", uid, f"Invalid area_sqft: {area}"))
            except (TypeError, ValueError):
                issues.append(ValidationIssue("invalid_area", "units", uid, "Non-numeric or missing area_sqft"))

            avail = str(r.get("availability_status") or "").strip()
            if avail not in self.VALID_AVAILABILITY:
                issues.append(
                    ValidationIssue("invalid_availability_status", "units", uid, f"Unknown status '{avail}'")
                )
        return issues

