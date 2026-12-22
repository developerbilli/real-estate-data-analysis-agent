"""Tests for P0 formal Pydantic data contracts and schema drift detection."""

from decimal import Decimal
import pytest
from pydantic import ValidationError

from ingestion.contracts import (
    ProjectRecordContract,
    UnitRecordContract,
    detect_schema_drift,
)


def test_schema_drift_detection():
    expected = {"unit_id", "project_id", "price", "area_sqft"}
    actual = {"unit_id", "project_id", "asking_price", "area_sqft", "extra_col"}
    drift = detect_schema_drift(expected, actual)
    assert drift.has_drift is True
    assert drift.missing_columns == ["price"]
    assert drift.extra_columns == ["asking_price", "extra_col"]


def test_unit_contract_parsing_and_currency_rejection():
    u = UnitRecordContract(
        unit_id="U-1",
        project_id="P-1",
        area_sqft="1,200 sqft",
        area_type="super_built_up",
        price="₹65 Lac",
        availability_status="Available",
    )
    assert u.price == Decimal("6500000.0")
    assert u.availability_status == "available"
    assert u.area_type == "super_built_up"

    with pytest.raises(ValidationError):
        UnitRecordContract(
            unit_id="U-2",
            project_id="P-1",
            area_sqft=1000,
            price="$100,000",
            availability_status="available",
        )


def test_project_contract_flexible_dates():
    p = ProjectRecordContract(
        project_id="P-1",
        project_name="Green Valley Residency",
        developer_id="DEV-1",
        property_type="Residential",
        locality="Satellite",
        city="Ahmedabad",
        project_status="Active",
        launch_date="15/06/2024",
        possession_date="2027-06-01T00:00:00Z",
    )
    assert p.launch_date == "2024-06-15"
    assert p.possession_date == "2027-06-01"

