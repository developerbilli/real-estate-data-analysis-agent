"""Tests for Phase 15: Autonomous EDA, Statistical Relationships, Feature Registry, Validation & Leakage Prevention."""

from datetime import date
from pathlib import Path

from data_prep.eda_engine import (
    build_analysis_ready_dataset,
    discover_relationships,
    generate_eda_report,
    run_automated_eda,
)
from data_prep.feature_registry import (
    FEATURE_REGISTRY,
    check_feature_leakage,
    engineer_features,
    validate_features,
)
from hitl.approval_manager import ApprovalManager
from orchestration.checkpointing import DurableCheckpointer
from orchestration.graph import RealEstateWorkflowGraph
from orchestration.state import AgentState


def test_expanded_feature_registry_and_engineering():
    expected_features = {
        "price_per_sqft",
        "inventory_ratio",
        "sold_units",
        "inventory_pressure",
        "price_segment",
        "project_age_months",
        "locality_price_deviation_pct",
        "completion_risk_level",
    }
    assert expected_features.issubset(FEATURE_REGISTRY.keys())

    rows = [
        {
            "unit_id": "U1",
            "price": 8_000_000,
            "area_sqft": 1000,
            "available_units": 40,
            "total_units": 200,
            "monthly_sales_velocity": 8,
            "launch_date": "2025-12-22",
            "locality": "Satellite",
            "project_status": "Under Construction",
            "expected_completion": "2027-04-01",
        },
        {
            "unit_id": "U2",
            "price": 12_000_000,
            "area_sqft": 1000,
            "available_units": 10,
            "total_units": 100,
            "monthly_sales_velocity": 5,
            "launch_date": "2024-12-22",
            "locality": "Satellite",
            "project_status": "Completed",
            "expected_completion": "2025-01-01",
        },
    ]
    raw_snapshot = [dict(r) for r in rows]
    enriched = engineer_features(rows, reference_date=date(2026, 12, 22))
    # Original rows are never mutated
    assert rows == raw_snapshot

    assert enriched[0]["price_per_sqft"] == 8000.0
    assert enriched[0]["inventory_ratio"] == 20.0
    assert enriched[0]["sold_units"] == 160
    assert enriched[0]["inventory_pressure"] == 5.0
    assert enriched[0]["price_segment"] == "Mid-range"
    assert 11.9 <= enriched[0]["project_age_months"] <= 12.1
    # Satellite avg psf = (8000 + 12000)/2 = 10000 -> -20% and +20%
    assert enriched[0]["locality_price_deviation_pct"] == -20.0
    assert enriched[1]["locality_price_deviation_pct"] == 20.0
    assert enriched[0]["completion_risk_level"] == "high"
    assert enriched[1]["completion_risk_level"] == "completed"


def test_reference_rows_prevent_cohort_leakage_in_feature_engineering():
    train = [{"unit_id": "T1", "price": 5_000_000, "area_sqft": 1000, "locality": "Bopal"}]
    test = [{"unit_id": "E1", "price": 7_500_000, "area_sqft": 1000, "locality": "Bopal"}]
    enriched_test = engineer_features(test, reference_rows=train)
    # Reference avg psf is strictly 5000 (from train), so 7500 is +50%
    assert enriched_test[0]["locality_price_deviation_pct"] == 50.0


def test_feature_validation_catches_invalid_values():
    bad_rows = [
        {"unit_id": "U1", "price_per_sqft": float("nan"), "inventory_ratio": 120.0, "price_segment": "Ultra"},
        {"unit_id": "U2", "price_per_sqft": -10.0, "inventory_ratio": 25.0, "price_segment": "Budget"},
    ]
    report = validate_features(bad_rows)
    assert report.passed is False
    msgs = [i.message for i in report.issues]
    assert any("non-finite" in m for m in msgs)
    assert any("[0, 100]" in m for m in msgs)
    assert any("non-negative" in m for m in msgs)
    assert any("Invalid price_segment" in m for m in msgs)


def test_leakage_prevention_detects_direct_formula_proxy_and_temporal():
    rows = [
        {"unit_id": f"U{i}", "price": i * 1_000_000, "proxy_col": i * 2_000_000, "area_sqft": 1000}
        for i in range(1, 8)
    ]
    rep = check_feature_leakage(
        feature_names=["price", "price_per_sqft", "proxy_col", "inventory_ratio"],
        target_column="price",
        rows=rows,
    )
    assert rep.is_leakage_free is False
    issue_types = {i.feature: i.leakage_type for i in rep.issues}
    assert issue_types["price"] == "direct_target"
    assert issue_types["price_per_sqft"] == "formula_dependency"
    assert issue_types["proxy_col"] == "statistical_proxy"
    assert "inventory_ratio" in rep.safe_features

    # Temporal split overlap check
    train = [{"transaction_date": "2026-03-10"}]
    test = [{"transaction_date": "2026-03-01"}]
    t_rep = check_feature_leakage(
        feature_names=["inventory_ratio"],
        target_column="absorption",
        train_rows=train,
        test_rows=test,
        time_column="transaction_date",
    )
    assert t_rep.is_leakage_free is False
    assert any(i.leakage_type == "temporal_overlap" for i in t_rep.issues)


def test_automated_eda_statistical_relationships_mom_and_outliers():
    rows = [
        {"unit_id": "U1", "price": 4_000_000, "area_sqft": 800, "locality": "Bopal", "property_type": "Residential", "availability_status": "Sold", "developer": "DevA", "transaction_date": "2026-01-15"},
        {"unit_id": "U2", "price": 5_000_000, "area_sqft": 1000, "locality": "Bopal", "property_type": "Residential", "availability_status": "Available", "developer": "DevA", "transaction_date": "2026-02-15"},
        {"unit_id": "U3", "price": 6_000_000, "area_sqft": 1200, "locality": "Satellite", "property_type": "Commercial", "availability_status": "Sold", "developer": "DevB", "transaction_date": "2026-02-20"},
        {"unit_id": "U4", "price": 7_000_000, "area_sqft": 1400, "locality": "Satellite", "property_type": "Commercial", "availability_status": "Available", "developer": "DevB"},
        {"unit_id": "U5", "price": 50_000_000, "area_sqft": 1000, "locality": "Satellite", "property_type": "Commercial", "availability_status": "Available", "developer": "DevB"},
    ]
    enriched = engineer_features(rows)
    eda = run_automated_eda(enriched)
    cats = eda["categories"]

    assert cats["data_quality"]["completeness_pct"] > 90
    assert cats["univariate"]["price_distribution"]["count"] == 5
    assert cats["univariate"]["price_distribution"]["p90"] is not None
    assert cats["bivariate"]["price_vs_area_corr"] is not None
    assert "DevA" in cats["bivariate"]["developer_inventory"]
    assert cats["time_series"]["mom_price_change_pct"] is not None
    assert cats["time_series"]["missing_intermediate_months"] is False
    assert cats["anomaly"]["price_iqr_outliers"]["outlier_count"] == 1
    assert "U5" in cats["anomaly"]["price_iqr_outliers"]["outlier_unit_ids"]

    # Non-consecutive months must withhold MoM instead of fabricating it
    gap_rows = [
        {"unit_id": "G1", "price": 4_000_000, "area_sqft": 1000, "transaction_date": "2026-01-10"},
        {"unit_id": "G2", "price": 6_000_000, "area_sqft": 1000, "transaction_date": "2026-03-10"},
    ]
    gap_eda = run_automated_eda(gap_rows)
    assert gap_eda["categories"]["time_series"]["missing_intermediate_months"] is True
    assert gap_eda["categories"]["time_series"]["mom_price_change_pct"] is None

    rels = discover_relationships(enriched)
    assert len(rels) >= 2


def test_build_analysis_ready_dataset_and_eda_report():
    rows = [
        {"unit_id": "U1", "price": 5_000_000, "area_sqft": 1000, "locality": "Bopal", "property_type": "Residential", "availability_status": "Available"},
        {"unit_id": "U2", "price": 8_000_000, "area_sqft": 1200, "locality": "Satellite", "property_type": "Residential", "availability_status": "Sold"},
        {"unit_id": "U3", "price": 12_000_000, "area_sqft": 1500, "locality": "Satellite", "property_type": "Commercial", "availability_status": "Available"},
    ]
    res = build_analysis_ready_dataset(rows, dataset_id="ds_p15", target_column="price")
    assert len(res.rows) == 3
    assert res.feature_validation.passed is True
    assert res.leakage_report is not None
    assert "price_per_sqft" in res.leakage_report.flagged_features
    assert "# Automated EDA Report — ds_p15" in res.eda_report.markdown_report
    assert len(res.eda_report.limitations) >= 1


def test_phase15_integrated_into_canonical_workflow(tmp_path: Path):
    csv_file = tmp_path / "units_p15.csv"
    csv_file.write_text(
        "unit_id,project_id,availability_status,price,area_sqft,locality\n"
        "U1,P1,Available,5000000,1000,Bopal\n"
        "U2,P1,Sold,7500000,1250,Satellite\n"
        "U3,P1,Available,9000000,1500,Satellite\n",
        encoding="utf-8",
    )
    graph = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp"),
        approval_manager=ApprovalManager(storage_path=tmp_path / "app.db"),
    )
    state = graph.run(
        AgentState(task_id="task_p15", dataset_ids=["ds_p15"], user_query="Analyze pricing"),
        dataset_path=csv_file,
    )
    assert state.data_profile is not None
    assert "eda" in state.data_profile
    assert "eda_report" in state.data_profile
    assert "feature_validation" in state.data_profile
    assert state.data_profile["feature_validation"]["passed"] is True
    assert "# Automated EDA Report" in state.data_profile["eda_report"]["markdown_report"]

