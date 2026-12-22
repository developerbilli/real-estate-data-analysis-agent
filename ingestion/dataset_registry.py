"""Relational dataset registry and foreign-key validator."""

from dataclasses import dataclass, field
from typing import Dict, List

from .loader import StandardizedDataset
from .storage import DatasetMetadata


@dataclass
class RegisteredDataset:
    name: str
    metadata: DatasetMetadata
    data: StandardizedDataset


@dataclass
class RelationshipValidationResult:
    valid: bool
    orphan_units: List[str] = field(default_factory=list)
    orphan_transactions: List[str] = field(default_factory=list)
    missing_parent_datasets: List[str] = field(default_factory=list)


class DatasetRegistry:
    """Manages registered datasets and validates relational foreign keys."""

    def __init__(self) -> None:
        self._datasets: Dict[str, RegisteredDataset] = {}

    def register(self, name: str, metadata: DatasetMetadata, data: StandardizedDataset) -> None:
        self._datasets[name] = RegisteredDataset(name=name, metadata=metadata, data=data)

    def get(self, name: str) -> RegisteredDataset:
        if name not in self._datasets:
            raise KeyError(f"Dataset '{name}' is not registered.")
        return self._datasets[name]

    def list_names(self) -> List[str]:
        return list(self._datasets.keys())

    def validate_relationships(self) -> RelationshipValidationResult:
        orphan_units: List[str] = []
        orphan_transactions: List[str] = []
        missing_parents: List[str] = []

        if "units" in self._datasets and "projects" not in self._datasets:
            missing_parents.append("projects")
        if "transactions" in self._datasets and "units" not in self._datasets:
            missing_parents.append("units")

        if "projects" in self._datasets and "units" in self._datasets:
            project_ids = {r.get("project_id") for r in self._datasets["projects"].data.rows}
            for u in self._datasets["units"].data.rows:
                if u.get("project_id") not in project_ids:
                    orphan_units.append(str(u.get("unit_id")))

        if "units" in self._datasets and "transactions" in self._datasets:
            unit_ids = {r.get("unit_id") for r in self._datasets["units"].data.rows}
            for t in self._datasets["transactions"].data.rows:
                if t.get("unit_id") not in unit_ids:
                    orphan_transactions.append(str(t.get("transaction_id")))

        return RelationshipValidationResult(
            valid=(len(orphan_units) == 0 and len(orphan_transactions) == 0 and len(missing_parents) == 0),
            orphan_units=orphan_units,
            orphan_transactions=orphan_transactions,
            missing_parent_datasets=missing_parents,
        )

