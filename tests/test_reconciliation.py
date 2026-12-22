"""Reconciliation tests for inventory, pricing, and typed metric definitions."""

from metrics.inventory_metrics import compute_area_wise_inventory, compute_inventory_summary
from metrics.metric_registry import TYPED_METRIC_REGISTRY


def test_inventory_reconciliation_mutually_exclusive():
    units = [
        {"unit_id": "U1", "project_id": "P1", "availability_status": "Available"},
        {"unit_id": "U2", "project_id": "P1", "availability_status": "Sold"},
        {"unit_id": "U3", "project_id": "P1", "availability_status": "Reserved"},
        {"unit_id": "U4", "project_id": "P1", "availability_status": "Blocked"},
    ]
    inv = compute_inventory_summary(units)
    assert inv["total_units"] == inv["available_units"] + inv["sold_units"] + inv["reserved_units"] + inv["other_units"]
    assert inv["unsold_units"] == 2  # Available + Reserved; Blocked excluded from saleable


def test_project_vs_unit_inventory_reconciliation():
    projects = [
        {"project_id": "P1", "locality": "Satellite"},
        {"project_id": "P2", "locality": "Bopal"},
    ]
    units = [
        {"unit_id": "U1", "project_id": "P1", "availability_status": "Available"},
        {"unit_id": "U2", "project_id": "P1", "availability_status": "Sold"},
        {"unit_id": "U3", "project_id": "P2", "availability_status": "Available"},
    ]
    inv = compute_inventory_summary(units)
    area_inv = compute_area_wise_inventory(units, projects)
    assert sum(v["total_units"] for v in area_inv.values()) == inv["total_units"]
    assert sum(v["available_units"] for v in area_inv.values()) == inv["available_units"]


def test_typed_metric_registry_present():
    assert TYPED_METRIC_REGISTRY["available_units"].aggregation_level == "project"
    assert TYPED_METRIC_REGISTRY["available_units"].version == "1.0"

