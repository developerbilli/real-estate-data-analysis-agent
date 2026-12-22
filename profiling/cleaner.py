"""Cleaning approval workflow: approve, reject, exclude, or mark unresolved without mutating source."""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Set

from .validator import ValidationIssue


@dataclass
class CleaningImpact:
    decision: str  # approved | rejected | excluded | unresolved
    before_count: int
    after_count: int
    excluded_ids: List[str] = field(default_factory=list)
    audit_log: List[str] = field(default_factory=list)


class DataCleaner:
    """Applies approved cleaning decisions on a copy of records; never mutates source."""

    def apply_decision(
        self,
        rows: List[Dict[str, Any]],
        issues: List[ValidationIssue],
        id_field: str,
        target_rule: str,
        decision: str,
    ) -> tuple:
        if decision not in ("approved", "rejected", "excluded", "unresolved"):
            raise ValueError(f"Invalid decision: {decision}")

        working = deepcopy(rows)
        affected_ids: Set[str] = {i.record_id for i in issues if i.rule == target_rule}
        before_count = len(working)

        if decision in ("approved", "excluded"):
            cleaned = [r for r in working if str(r.get(id_field, "")) not in affected_ids]
            log = f"Decision '{decision}' for rule '{target_rule}': excluded {len(affected_ids)} record(s)."
        else:
            cleaned = working
            log = f"Decision '{decision}' for rule '{target_rule}': retained all {before_count} record(s)."

        impact = CleaningImpact(
            decision=decision,
            before_count=before_count,
            after_count=len(cleaned),
            excluded_ids=sorted(affected_ids) if decision in ("approved", "excluded") else [],
            audit_log=[log],
        )
        return cleaned, impact

