"""Real-world dataset stress & edge-case tests: large CSVs, inconsistent headers, malformed rows."""

import csv
from pathlib import Path
import pytest
from pydantic import ValidationError

from ingestion.contracts import UnitRecordContract, detect_schema_drift
from ingestion.loader import DatasetLoadError, DatasetLoader
from metrics.inventory_metrics import compute_inventory_summary
from profiling.quality_gate import DataQualityGate


def test_inconsistent_headers_and_missing_columns_blocked(tmp_path: Path):
    bad_csv = tmp_path / "bad_headers.csv"
    bad_csv.write_text("unit_id,project_id,asking_price\nU1,P1,5000000\n", encoding="utf-8")

    loader = DatasetLoader()
    ds = loader.load(bad_csv)
    drift = detect_schema_drift({"unit_id", "project_id", "price", "area_sqft"}, set(ds.columns))
    assert drift.has_drift is True

    gate = DataQualityGate().evaluate(missing_columns=drift.missing_columns, orphan_ids=[])
    assert gate.status == "BLOCKED"
    assert "price" in gate.blocking_reasons[0]


def test_malformed_records_never_produce_silent_metrics():
    with pytest.raises(ValidationError):
        UnitRecordContract(
            unit_id="U1",
            project_id="P1",
            area_sqft=-500,
            price="₹50 Lac",
            availability_status="available",
        )


def test_large_5000_row_dataset_and_latin1_encoding(tmp_path: Path):
    large_csv = tmp_path / "large_units.csv"
    with large_csv.open("w", newline="", encoding="latin-1") as f:
        w = csv.DictWriter(f, fieldnames=["unit_id", "project_id", "availability_status", "price", "area_sqft"])
        w.writeheader()
        for i in range(5000):
            w.writerow({
                "unit_id": f"U-{i}",
                "project_id": "P-1",
                "availability_status": "Available" if i % 2 == 0 else "Sold",
                "price": 5000000,
                "area_sqft": 1000,
            })

    loader = DatasetLoader()
    ds = loader.load(large_csv)
    assert len(ds.rows) == 5000

    inv = compute_inventory_summary(ds.rows)
    assert inv["total_units"] == 5000
    assert inv["available_units"] == 2500
    assert inv["sold_units"] == 2500


def test_empty_file_rejected_with_clear_error(tmp_path: Path):
    empty_csv = tmp_path / "empty.csv"
    empty_csv.write_text("", encoding="utf-8")
    with pytest.raises(DatasetLoadError, match="empty"):
        DatasetLoader().load(empty_csv)


def test_legacy_xls_rejected_cleanly(tmp_path: Path):
    xls_file = tmp_path / "legacy.xls"
    xls_file.write_bytes(b"legacy")
    with pytest.raises(DatasetLoadError, match="Unsupported file extension"):
        DatasetLoader().load(xls_file)

