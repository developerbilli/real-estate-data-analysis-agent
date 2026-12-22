"""Formal Pydantic data contracts, schema drift detection, and multi-format parsers."""

from datetime import datetime
from decimal import Decimal
from typing import Dict, List, Literal, Optional, Set
from pydantic import BaseModel, Field, field_validator

from profiling.normalizers import parse_area_sqft, parse_price_to_inr

SUPPORTED_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%Y/%m/%d")


def parse_flexible_date(val: str) -> str:
    s = str(val or "").strip()
    if not s:
        raise ValueError("Empty date string")
    # Handle ISO-8601 with time/timezone
    if "T" in s:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).date().isoformat()
    for fmt in SUPPORTED_DATE_FORMATS:
        try:
            return datetime.strptime(s, fmt).date().isoformat()
        except ValueError:
            continue
    raise ValueError(f"Unrecognized date format: '{s}'")


class SchemaDriftReport(BaseModel):
    has_drift: bool
    missing_columns: List[str] = Field(default_factory=list)
    extra_columns: List[str] = Field(default_factory=list)


def detect_schema_drift(expected_columns: Set[str], actual_columns: Set[str]) -> SchemaDriftReport:
    missing = sorted(expected_columns - actual_columns)
    extra = sorted(actual_columns - expected_columns)
    return SchemaDriftReport(
        has_drift=bool(missing or extra),
        missing_columns=missing,
        extra_columns=extra,
    )


class UnitRecordContract(BaseModel):
    unit_id: str
    project_id: str
    area_sqft: float = Field(gt=0)
    area_type: Literal["carpet", "built_up", "super_built_up"] = "carpet"
    price: Decimal = Field(gt=0)
    availability_status: Literal["available", "sold", "reserved", "blocked"]

    @field_validator("availability_status", mode="before")
    @classmethod
    def _norm_status(cls, v: str) -> str:
        return str(v or "").strip().lower()

    @field_validator("price", mode="before")
    @classmethod
    def _norm_price(cls, v) -> Decimal:
        s = str(v or "")
        if any(cur in s.upper() for cur in ("USD", "$", "EUR", "€", "GBP", "£")):
            raise ValueError(f"Unsupported non-INR currency in '{s}'.")
        parsed = parse_price_to_inr(v)
        if parsed is None:
            raise ValueError(f"Invalid or missing price: '{v}'")
        return Decimal(str(parsed))

    @field_validator("area_sqft", mode="before")
    @classmethod
    def _norm_area(cls, v) -> float:
        parsed = parse_area_sqft(v)
        if parsed is None:
            raise ValueError(f"Invalid area_sqft: '{v}'")
        return parsed


class ProjectRecordContract(BaseModel):
    project_id: str
    project_name: str
    developer_id: str
    property_type: Literal["residential", "commercial"]
    locality: str
    city: str
    project_status: Literal["upcoming", "active", "completed"]
    launch_date: str
    possession_date: str

    @field_validator("property_type", "project_status", mode="before")
    @classmethod
    def _norm_lower(cls, v: str) -> str:
        return str(v or "").strip().lower()

    @field_validator("launch_date", "possession_date", mode="before")
    @classmethod
    def _norm_date(cls, v: str) -> str:
        return parse_flexible_date(v)


class TransactionRecordContract(BaseModel):
    transaction_id: str
    unit_id: str
    transaction_date: str
    transaction_price: Decimal = Field(gt=0)
    discount: Decimal = Field(ge=0, default=Decimal("0"))

    @field_validator("transaction_date", mode="before")
    @classmethod
    def _norm_date(cls, v: str) -> str:
        return parse_flexible_date(v)

