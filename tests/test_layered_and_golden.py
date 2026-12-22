"""Property-based invariants and golden dataset tests."""

import math
import random

from metrics.inventory_metrics import compute_inventory_summary
from metrics.pricing_metrics import compute_pricing_summary
from metrics.sales_metrics import compute_sales_absorption_rate
from verification.layered_verifier import LayeredVerifier


def test_inventory_and_pricing_invariants():
    base_units = [
        {"unit_id": "U1", "project_id": "P1", "availability_status": "Available", "price": 5_000_000, "area_sqft": 1000},
        {"unit_id": "U2", "project_id": "P1", "availability_status": "Sold", "price": 7_000_000, "area_sqft": 1000},
        {"unit_id": "U3", "project_id": "P1", "availability_status": "Reserved", "price": 6_000_000, "area_sqft": 1000},
    ]

    # 1. Reordering input rows does not change aggregate metrics
    shuffled = list(base_units)
    random.Random(42).shuffle(shuffled)
    assert compute_inventory_summary(base_units) == compute_inventory_summary(shuffled)
    assert compute_pricing_summary(base_units) == compute_pricing_summary(shuffled)

    # 2. Adding a sold unit does not increase available inventory
    before = compute_inventory_summary(base_units)["available_units"]
    with_sold = base_units + [{"unit_id": "U4", "project_id": "P1", "availability_status": "Sold", "price": 8_000_000, "area_sqft": 1000}]
    after = compute_inventory_summary(with_sold)["available_units"]
    assert after == before

    # 3. Zero denominator never returns inf or NaN
    rate = compute_sales_absorption_rate(10, 0)
    assert rate is None or (not math.isinf(rate) and not math.isnan(rate))


def test_golden_dataset_and_layered_verifier():
    golden_units = [
        {"unit_id": "G1", "project_id": "GP1", "availability_status": "Available", "price": 4_000_000, "area_sqft": 1000},
        {"unit_id": "G2", "project_id": "GP1", "availability_status": "Sold", "price": 6_000_000, "area_sqft": 1000},
    ]
    verifier = LayeredVerifier()
    res = verifier.verify_all(
        unit_rows=golden_units,
        reported_metrics={"avg_price": 5_000_000.0},
        valid_project_ids={"GP1"},
        insight_texts=["Average price is ₹50 lakh."],
        benchmark_tier="High",
        approval_required=True,
        approval_status="approved",
    )
    assert res.passed is True
    assert res.status == "VERIFIED"

