"""Data Profiling Agent: identifies schema, missing values, duplicates, and inventory anomalies."""

import csv
from pathlib import Path
from typing import Dict, List, Optional

from .models import DataAnomaly, ProfilingReport, ProjectRecord


def _to_float(val: str) -> Optional[float]:
    val = (val or "").strip()
    if not val:
        return None
    try:
        return float(val)
    except ValueError:
        return None


def _to_int(val: str) -> int:
    val = (val or "").strip()
    if not val:
        return 0
    return int(float(val))


class DataProfilingAgent:
    """Profiles CSV datasets, detects anomalies, and flags ambiguous issues for human review."""

    def profile_csv(self, csv_path: Path) -> ProfilingReport:
        with csv_path.open("r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            columns = list(reader.fieldnames or [])
            raw_rows = list(reader)

        anomalies: List[DataAnomaly] = []
        clean_records: List[ProjectRecord] = []
        seen_ids: Dict[str, int] = {}

        for row_idx, row in enumerate(raw_rows, start=1):
            pid = (row.get("project_id") or "").strip()
            total_units = _to_int(row.get("total_units", "0"))
            available_units = _to_int(row.get("available_units", "0"))
            sold_units = _to_int(row.get("sold_units", "0"))
            price = _to_float(row.get("price", ""))
            ppsf = _to_float(row.get("price_per_sqft", ""))

            # Check duplicate project_id
            if pid in seen_ids:
                anomalies.append(
                    DataAnomaly(
                        project_id=pid,
                        anomaly_type="duplicate_project_id",
                        description=(
                            f"Duplicate project_id '{pid}' at row {row_idx} "
                            f"(first seen at row {seen_ids[pid]})."
                        ),
                        requires_human_review=True,
                        suggested_action="Verify whether duplicate row should be merged or removed.",
                    )
                )
            else:
                seen_ids[pid] = row_idx

            # Check missing price
            if price is None:
                anomalies.append(
                    DataAnomaly(
                        project_id=pid,
                        anomaly_type="missing_price",
                        description=f"Project '{pid}' is missing property price.",
                        requires_human_review=False,
                        suggested_action="Excluded from price-based segmentation; retained for unit counts.",
                    )
                )

            # Check invalid inventory: available_units > total_units
            if available_units > total_units:
                anomalies.append(
                    DataAnomaly(
                        project_id=pid,
                        anomaly_type="invalid_inventory",
                        description=(
                            f"Project '{pid}' has available_units ({available_units}) > "
                            f"total_units ({total_units})."
                        ),
                        requires_human_review=True,
                        suggested_action=(
                            "No silent correction applied. Ask user whether total_units or "
                            "available_units is authoritative."
                        ),
                    )
                )
                # Exclude ambiguous inventory record from clean calculations until reviewed
                continue

            # Check consistency: available + sold != total
            if available_units + sold_units != total_units:
                anomalies.append(
                    DataAnomaly(
                        project_id=pid,
                        anomaly_type="inventory_mismatch",
                        description=(
                            f"Project '{pid}': available ({available_units}) + sold ({sold_units}) "
                            f"!= total ({total_units})."
                        ),
                        requires_human_review=True,
                        suggested_action="Verify unit counts against source records.",
                    )
                )

            clean_records.append(
                ProjectRecord(
                    project_id=pid,
                    project_name=(row.get("project_name") or "").strip(),
                    property_type=(row.get("property_type") or "").strip(),
                    area=(row.get("area") or "").strip(),
                    price=price,
                    price_per_sqft=ppsf,
                    total_units=total_units,
                    available_units=available_units,
                    sold_units=sold_units,
                    project_status=(row.get("project_status") or "").strip(),
                    possession_date=(row.get("possession_date") or "").strip(),
                    developer=(row.get("developer") or "").strip(),
                )
            )

        return ProfilingReport(
            total_rows=len(raw_rows),
            columns=columns,
            anomalies=anomalies,
            clean_records=clean_records,
        )

