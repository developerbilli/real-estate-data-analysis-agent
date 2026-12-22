"""Regression tests for risk semantics, forecasting honesty, benchmarks, expanded cleaning, EDA stats, and shadow mode."""

from pathlib import Path

from benchmarks.benchmark_registry import Benchmark, BenchmarkRegistry
from data_prep.cleaning_pipeline import run_cleaning_pipeline
from data_prep.eda_engine import run_automated_eda
from hitl.approval_manager import ApprovalManager
from intelligence.forecasting import estimate_monthly_sales_velocity, forecast_inventory_depletion
from learning.adaptive_controller import AdaptivePolicyController
from learning.feedback_service import FeedbackLearningService
from learning.offline_rl import PolicyRegistry
from orchestration.checkpointing import DurableCheckpointer
from orchestration.graph import RealEstateWorkflowGraph
from orchestration.state import AgentState
from risk.risk_scoring import RiskScorer


def test_risk_scoring_semantics_ref_date_and_single_locality():
    scorer = RiskScorer()
    # Developer risk evidence must display resolved ISO date, never 'None'
    dev_risks = scorer.evaluate_developer_risks(
        [
            {"project_id": "P1", "developer_id": "DEV-A", "project_status": "Under Construction", "possession_date": "2024-01-01"},
            {"project_id": "P2", "developer_id": "DEV-A", "project_status": "Under Construction", "possession_date": "2024-06-01"},
            {"project_id": "P3", "developer_id": "DEV-A", "project_status": "Under Construction", "possession_date": "2024-09-01"},
        ]
    )
    assert len(dev_risks) == 1
    assert "None" not in " ".join(dev_risks[0].evidence)

    # Single locality should NOT trigger concentration risk
    single_loc = [
        {"unit_id": f"U{i}", "project_id": "P1", "locality": "Bopal", "availability_status": "Available"}
        for i in range(5)
    ]
    risks = scorer.evaluate_location_risks(single_loc)
    assert any(r.category == "Location risk" for r in risks)
    assert not any(r.category == "Concentration risk" for r in risks)


def test_forecasting_never_fabricates_velocity():
    no_dates = [{"unit_id": "U1", "availability_status": "Sold"}]
    vel, src = estimate_monthly_sales_velocity(no_dates)
    assert vel is None
    assert src == "insufficient_transaction_history"

    fc_missing = forecast_inventory_depletion(available_units=10, monthly_sales_velocity=vel, velocity_source=src)
    assert fc_missing.status == "insufficient_velocity_data"
    assert fc_missing.months_to_deplete is None

    assert forecast_inventory_depletion(available_units=0, monthly_sales_velocity=2.0).status == "depleted"
    assert forecast_inventory_depletion(available_units=-1, monthly_sales_velocity=2.0).status == "invalid_input"

    dated = [
        {"unit_id": "U1", "availability_status": "Sold", "transaction_date": "2026-01-10"},
        {"unit_id": "U2", "availability_status": "Sold", "transaction_date": "2026-02-10"},
        {"unit_id": "U3", "availability_status": "Sold", "transaction_date": "2026-02-20"},
        {"unit_id": "U4", "availability_status": "Sold", "transaction_date": "2026-03-05"},
    ]
    vel2, src2 = estimate_monthly_sales_velocity(dated)
    assert vel2 == 1.3333
    assert src2 == "observed_transactions_3m"


def test_workflow_integrates_benchmark_governance_and_comparison(tmp_path: Path):
    csv_file = tmp_path / "units_bm.csv"
    csv_file.write_text(
        "unit_id,project_id,availability_status,price,area_sqft,locality,property_type\n"
        "U1,P1,Available,6000000,1000,Satellite,Residential\n"
        "U2,P1,Sold,6000000,1000,Satellite,Residential\n",
        encoding="utf-8",
    )
    reg = BenchmarkRegistry()
    reg.add(
        Benchmark(
            metric_name="avg_price_per_sqft",
            value=5000.0,
            unit="INR/sqft",
            category="internal",
            location="Satellite",
            property_type="Residential",
            source="Internal Verified Q4",
            period="2026-Q4",
            sample_size=30,
            price_basis="transaction",
        )
    )
    graph = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp"),
        approval_manager=ApprovalManager(storage_path=tmp_path / "app.db"),
        benchmark_registry=reg,
    )
    state = graph.run(
        AgentState(task_id="task_bm", dataset_ids=["ds_bm"], user_query="Compare pricing"),
        dataset_path=csv_file,
    )
    assert len(state.benchmarks) == 1
    assert state.benchmarks[0]["status"] == "compared"
    assert state.benchmarks[0]["difference_pct"] == 20.0
    assert state.benchmarks[0]["confidence_tier"] in ("high", "medium", "low")


def test_expanded_cleaning_pipeline_checks_duplicates_outliers_and_checksum():
    raw = [
        {"unit_id": "U1", "property_type": "res", "locality": "s.g. highway", "availability_status": "available", "price": "50 lakh", "area_sqft": "1000 sqft", "available_units": 10, "total_units": 20},
        {"unit_id": "U1", "property_type": "res", "locality": "s.g. highway", "availability_status": "available", "price": "50 lakh", "area_sqft": "1000 sqft", "available_units": 10, "total_units": 20},
        {"unit_id": "U2", "property_type": "comm", "locality": "Bopal", "availability_status": "Sold", "price": 5_500_000, "area_sqft": 1000, "transaction_date": "12/05/26"},
        {"unit_id": "U2", "property_type": "comm", "locality": "Bopal", "availability_status": "Available", "price": 5_500_000, "area_sqft": 1000},
        {"unit_id": "U3", "property_type": "res", "locality": "Bopal", "availability_status": "Available", "price": "not_a_price", "area_sqft": 1000},
        {"unit_id": "U4", "property_type": "res", "locality": "Bopal", "availability_status": "Available", "price": 6_000_000, "area_sqft": 1000, "available_units": 25, "total_units": 20},
        {"unit_id": "U5", "property_type": "res", "locality": "Bopal", "availability_status": "Available", "price": 50_000_000, "area_sqft": 1000},
        {"unit_id": "U6", "property_type": "res", "locality": "Bopal", "availability_status": "Available", "price": 5_200_000, "area_sqft": 1000},
    ]
    res = run_cleaning_pipeline(raw)
    assert len(res.dataset_checksum) == 64
    assert res.quality_summary["quarantined_count"] == 4  # U3, U4, exact dup U1, conflicting dup U2
    assert res.quality_summary["exact_duplicates"] == 1
    assert res.quality_summary["conflicting_duplicates"] == 1
    assert res.quality_summary["outlier_count"] == 1
    assert res.cleaned_rows[0]["property_type"] == "Residential"
    assert res.cleaned_rows[0]["locality"] == "SG Highway"
    assert any(s["issue"] == "ambiguous_date_format" for s in res.suggested_fixes)


def test_eda_advanced_statistical_fields():
    rows = [
        {"unit_id": "U1", "price": 4_000_000, "area_sqft": 800, "locality": "Bopal", "availability_status": "Sold", "transaction_date": "2026-01-10"},
        {"unit_id": "U2", "price": 5_000_000, "area_sqft": 1000, "locality": "Bopal", "availability_status": "Sold", "transaction_date": "2026-02-10"},
        {"unit_id": "U3", "price": 6_000_000, "area_sqft": 1200, "locality": "Satellite", "availability_status": "Available"},
        {"unit_id": "U4", "price": 7_000_000, "area_sqft": 1400, "locality": "Satellite", "availability_status": "Available"},
    ]
    eda = run_automated_eda(rows)
    cats = eda["categories"]
    assert cats["bivariate"]["spearman_price_area_corr"] == 1.0
    assert cats["bivariate"]["price_vs_area_slope_inr_per_sqft"] == 5000.0
    assert "Bopal" in cats["geospatial"]["locality_avg_price_per_sqft"]
    assert cats["time_series"]["observed_monthly_sales_velocity"] == 1.0


def test_adaptive_controller_shadow_mode_keeps_baseline_and_logs_recommendation(tmp_path: Path):
    svc = FeedbackLearningService(records_db_path=tmp_path / "lr.db", policy_db_path=tmp_path / "lp.db")
    reg = PolicyRegistry(db_path=tmp_path / "reg.db")
    ctrl = AdaptivePolicyController(feedback_service=svc, policy_registry=reg, mode="shadow")

    decision = ctrl.choose_strategy(
        domain="data_cleaning",
        context_key="ctx",
        candidates=["drop_incomplete", "contract_validation_and_quarantine"],
        tenant_id="org_x",
    )
    assert decision["mode"] == "shadow"
    assert decision["selected_action"] == "contract_validation_and_quarantine"
    assert "shadow_recommendation" in decision

    recs = [{"recommendation_type": "r1"}, {"recommendation_type": "r2"}]
    assert ctrl.personalize_recommendations(recs, "ctx", tenant_id="org_x") == recs


def test_phase13_decimal_price_non_inr_and_inventory_warnings():
    from data_prep.unstructured_extractor import extract_project_entities

    rec = extract_project_entities(
        "Project: Sky Heights\n"
        "Location: Pune, Maharashtra\n"
        "Mixed-use 2BHK and 3BHK units starting at 1.2 Cr.\n"
        "Total units: 50\n"
        "Available units: 60\n",
        source_file="sky.txt",
    )
    assert rec.starting_price_inr == 12_000_000.0
    assert rec.property_type is None  # mixed-use must not force Residential
    assert "2BHK" in rec.configuration and "3BHK" in rec.configuration
    assert any("Inconsistent inventory" in w for w in rec.warnings)

    rec_usd = extract_project_entities("Project: Global Tower\nstarting at $500000\n", source_file="g.txt")
    assert rec_usd.starting_price_inr is None
    assert any("Non-INR" in w for w in rec_usd.warnings)


def test_phase14_unparseable_area_non_inr_negative_units_and_unknown_status():
    raw = [
        {"unit_id": "U1", "availability_status": "pending_legal", "price": 5_000_000, "area_sqft": 1000},
        {"unit_id": "U2", "availability_status": "Available", "price": "$500", "area_sqft": 1000},
        {"unit_id": "U3", "availability_status": "Available", "price": 5_000_000, "area_sqft": "invalid_area"},
        {"unit_id": "U4", "availability_status": "Available", "price": 5_000_000, "area_sqft": 1000, "available_units": -2, "total_units": 10},
    ]
    res = run_cleaning_pipeline(raw)
    assert len(res.cleaned_rows) == 1
    assert len(res.quarantined_rows) == 3
    issues = {s["issue"] for s in res.suggested_fixes}
    assert "unknown_availability_status" in issues
    assert all("fix_id" in s and s["status"] == "pending" for s in res.suggested_fixes)


def test_phase17_18_split_ess_sod_and_version_scoped_drift(tmp_path: Path):
    import pytest
    from learning.offline_rl import (
        CandidatePolicy,
        build_historical_decision_dataset,
        evaluate_policy_offline,
        split_decisions_temporal,
    )

    svc = FeedbackLearningService(records_db_path=tmp_path / "lr.db", policy_db_path=tmp_path / "lp.db")
    reg = PolicyRegistry(db_path=tmp_path / "reg.db")
    ctrl = AdaptivePolicyController(feedback_service=svc, policy_registry=reg, mode="active")

    from learning.offline_rl import split_decisions_grouped

    for ver in (1, 2):
        for i in range(3):
            d_bad = svc.record_decision(
                decision_id=f"db_v{ver}_{i}", dataset_version=ver, business_objective="obj",
                domain="data_cleaning", context={"context_key": "obj"},
                selected_action={"cleaning_strategy": "other"},
                available_actions=["safe_a", "other", "unseen_b"], propensity=0.5,
                policy_version="v1",
            )
            svc.record_verification_outcome(d_bad.decision_id, passed=False, data_quality_score=0.2, hard_constraint_violated=True)
            d = svc.record_decision(
                decision_id=f"d_v{ver}_{i}", dataset_version=ver, business_objective="obj",
                domain="data_cleaning", context={"context_key": "obj"},
                selected_action={"cleaning_strategy": "safe_a"},
                available_actions=["safe_a", "other", "unseen_b"], propensity=0.5,
                policy_version="v1",
            )
            svc.record_verification_outcome(d.decision_id, passed=True, data_quality_score=0.95)

    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train, eval_slice = split_decisions_grouped(ds.decisions, train_ratio=0.5)
    assert len(train) == 6 and len(eval_slice) == 6

    unseen_cand = CandidatePolicy(version="unseen_v1", domain="data_cleaning", default_action="unseen_b")
    base = CandidatePolicy(version="base_v0", domain="data_cleaning", default_action="safe_a")
    rep = evaluate_policy_offline(unseen_cand, base, eval_slice, reward_model_decisions=train, min_ess=5.0)
    assert any("zero logged overlap" in w for w in rep.warnings)
    assert any("min_ess" in w for w in rep.warnings)
    assert rep.recommended_for_promotion is False

    # Separation of duties: actor who registered policy cannot approve it
    good = CandidatePolicy(version="v2", domain="data_cleaning", default_action="safe_a")
    good_rep = evaluate_policy_offline(
        good,
        CandidatePolicy(version="b", domain="data_cleaning", default_action="other"),
        eval_slice,
        reward_model_decisions=train,
    )
    reg.register_candidate(good, good_rep, actor="admin_trainer", evaluation_decisions=eval_slice)
    with pytest.raises(PermissionError, match="Separation of duties"):
        reg.approve_policy("data_cleaning", "v2", approved_by="admin_trainer", approver_role="admin")
    reg.approve_policy("data_cleaning", "v2", approved_by="independent_admin", approver_role="admin")
    reg.activate_policy("data_cleaning", "v2", actor="independent_admin")

    # Old v1 failure must NOT trigger drift on newly active v2
    old_fail = svc.record_decision(
        decision_id="old_v1_fail", dataset_version=1, business_objective="obj",
        domain="data_cleaning", context={"context_key": "obj"},
        selected_action={"cleaning_strategy": "safe_a"},
        available_actions=["safe_a"], propensity=1.0,
        policy_version="v1",
    )
    svc.record_verification_outcome(old_fail.decision_id, passed=False, data_quality_score=0.1, hard_constraint_violated=True)
    drift_v2 = ctrl.monitor_policy_drift("data_cleaning", window_size=10, min_window_samples=3)
    assert drift_v2.sample_count == 0
    assert drift_v2.drift_detected is False


def test_selected_cleaning_strategy_actually_executes_in_workflow(tmp_path: Path):
    from learning.offline_rl import CandidatePolicy, build_historical_decision_dataset, evaluate_policy_offline

    csv_file = tmp_path / "units_missing_price.csv"
    csv_file.write_text(
        "unit_id,project_id,availability_status,price,area_sqft,locality,property_type\n"
        "U1,P1,Available,4000000,1000,Bopal,Residential\n"
        "U2,P1,Sold,5000000,1000,Bopal,Residential\n"
        "U3,P1,Available,6000000,1000,Bopal,Residential\n"
        "U4,P1,Available,,1000,Bopal,Residential\n",
        encoding="utf-8",
    )

    # 1. Direct cleaning pipeline comparison across all 3 strategies
    raw_rows = [
        {"unit_id": "U1", "availability_status": "Available", "price": 4_000_000, "area_sqft": 1000, "locality": "Bopal", "property_type": "Residential"},
        {"unit_id": "U2", "availability_status": "Sold", "price": 5_000_000, "area_sqft": 1000, "locality": "Bopal", "property_type": "Residential"},
        {"unit_id": "U3", "availability_status": "Available", "price": 6_000_000, "area_sqft": 1000, "locality": "Bopal", "property_type": "Residential"},
        {"unit_id": "U4", "availability_status": "Available", "price": None, "area_sqft": 1000, "locality": "Bopal", "property_type": "Residential"},
    ]
    r_drop = run_cleaning_pipeline(raw_rows, strategy="drop_incomplete")
    assert r_drop.strategy_executed == "drop_incomplete"
    assert r_drop.quality_summary["dropped_incomplete_count"] == 1
    assert len(r_drop.cleaned_rows) == 3

    r_imp = run_cleaning_pipeline(raw_rows, strategy="impute_cohort")
    assert r_imp.strategy_executed == "impute_cohort"
    assert r_imp.quality_summary["imputed_count"] == 1
    assert r_imp.cleaned_rows[3]["price"] == 5_000_000.0
    assert r_imp.cleaned_rows[3]["price_imputed"] is True

    r_keep = run_cleaning_pipeline(raw_rows, strategy="contract_validation_and_quarantine")
    assert r_keep.cleaned_rows[3]["price"] is None

    # 2. Active policy in workflow genuinely changes executed cleaning & logged action
    from learning.offline_rl import split_decisions_grouped

    svc = FeedbackLearningService(records_db_path=tmp_path / "lr.db", policy_db_path=tmp_path / "lp.db")
    reg = PolicyRegistry(db_path=tmp_path / "reg.db")
    for ver in (1, 2):
        for i in range(3):
            d_bad = svc.record_decision(
                decision_id=f"seed_bad_v{ver}_{i}", dataset_version=ver, business_objective="clean_obj",
                domain="data_cleaning", context={"context_key": "clean_obj"},
                selected_action={"cleaning_strategy": "drop_incomplete"},
                available_actions=["drop_incomplete", "impute_cohort", "contract_validation_and_quarantine"],
                propensity=0.5,
            )
            svc.record_verification_outcome(d_bad.decision_id, passed=False, data_quality_score=0.2, hard_constraint_violated=True)
            d = svc.record_decision(
                decision_id=f"seed_imp_v{ver}_{i}", dataset_version=ver, business_objective="clean_obj",
                domain="data_cleaning", context={"context_key": "clean_obj"},
                selected_action={"cleaning_strategy": "impute_cohort"},
                available_actions=["drop_incomplete", "impute_cohort", "contract_validation_and_quarantine"],
                propensity=0.5,
            )
            svc.record_verification_outcome(d.decision_id, passed=True, data_quality_score=0.95)
    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train_ds, eval_ds = split_decisions_grouped(ds.decisions, train_ratio=0.5)
    cand = CandidatePolicy(version="imp_v1", domain="data_cleaning", default_action="impute_cohort")
    ev = evaluate_policy_offline(
        cand,
        CandidatePolicy(version="b0", domain="data_cleaning", default_action="drop_incomplete"),
        eval_ds,
        reward_model_decisions=train_ds,
    )
    reg.register_candidate(cand, ev, actor="trainer", evaluation_decisions=eval_ds)
    reg.approve_policy("data_cleaning", "imp_v1", approved_by="approver", approver_role="admin")
    reg.activate_policy("data_cleaning", "imp_v1", actor="approver")

    ctrl_active = AdaptivePolicyController(feedback_service=svc, policy_registry=reg, mode="active")
    graph_active = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp_act"),
        approval_manager=ApprovalManager(storage_path=tmp_path / "app_act.db"),
        feedback_service=svc,
        adaptive_controller=ctrl_active,
    )
    st_imp = graph_active.run(
        AgentState(task_id="task_imp", dataset_ids=["ds_m"], user_query="Analyze"),
        dataset_path=csv_file,
        requested_by="alice",
        business_objective="clean_obj",
    )
    assert st_imp.policy_metadata["executed_action"] == "impute_cohort"
    assert st_imp.quality_report["cleaning_strategy"] == "impute_cohort"
    assert st_imp.quality_report["cleaning_summary"]["imputed_count"] == 1
    assert st_imp.quality_report["valid_count"] == 4
    rec = svc.store.get("dec_task_imp")
    assert rec.selected_action["cleaning_strategy"] == "impute_cohort"

    # Shadow mode executes safe baseline (quarantines missing price -> 3 valid rows) while recording shadow recommendation
    ctrl_shadow = AdaptivePolicyController(feedback_service=svc, policy_registry=reg, mode="shadow")
    graph_shadow = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp_sh"),
        approval_manager=ApprovalManager(storage_path=tmp_path / "app_sh.db"),
        feedback_service=svc,
        adaptive_controller=ctrl_shadow,
    )
    st_sh = graph_shadow.run(
        AgentState(task_id="task_sh", dataset_ids=["ds_m"], user_query="Analyze"),
        dataset_path=csv_file,
        requested_by="alice",
        business_objective="clean_obj",
    )
    assert st_sh.policy_metadata["executed_action"] == "contract_validation_and_quarantine"
    assert st_sh.policy_metadata["shadow_recommendation"]["selected_action"] == "impute_cohort"
    assert st_sh.quality_report["cleaning_strategy"] == "contract_validation_and_quarantine"
    assert st_sh.quality_report["valid_count"] == 3
    rec_sh = svc.store.get("dec_task_sh")
    assert rec_sh.selected_action["cleaning_strategy"] == "contract_validation_and_quarantine"


def test_phase13_location_provenance_and_rule_based_metadata(tmp_path: Path):
    from data_prep.unstructured_extractor import extract_project_from_file

    doc = tmp_path / "brochure.txt"
    doc.write_text(
        "Header line\n"
        "Project: Riverfront Park\n"
        "Location: Ahmedabad, Gujarat\n"
        "2BHK starting at 1.5 Cr.\n"
        "Total units: 120\n",
        encoding="utf-8",
    )
    rec = extract_project_from_file(doc)
    assert rec.extraction_method == "rule_based_regex"
    assert rec.completeness_score == rec.confidence
    assert rec.provenance_locations["project_name"] == "line:2"
    assert rec.provenance_locations["city"] == "line:3"
    assert rec.provenance_locations["total_units"] == "line:5"
    assert rec.starting_price_inr == 15_000_000.0


def test_cleaning_dedup_nan_inf_and_apply_approved_fixes():
    from data_prep.cleaning_pipeline import apply_approved_fixes

    raw = [
        {"unit_id": "U1", "availability_status": "pending_legal", "price": 5_000_000, "area_sqft": 1000},
        {"unit_id": "U1", "availability_status": "pending_legal", "price": 5_000_000, "area_sqft": 1000},  # exact dup
        {"unit_id": "U1", "availability_status": "Sold", "price": 6_000_000, "area_sqft": 1000},  # conflicting dup
        {"unit_id": "U2", "availability_status": "Available", "price": float("nan"), "area_sqft": 1000},
        {"unit_id": "U3", "availability_status": "Available", "price": 5_000_000, "area_sqft": 1000, "total_units": float("inf")},
    ]
    res = run_cleaning_pipeline(raw)
    # Only the single canonical U1 row stays in cleaned_rows; duplicates + NaN + Inf are quarantined
    assert len(res.cleaned_rows) == 1
    assert res.cleaned_rows[0]["unit_id"] == "U1"
    assert len(res.quarantined_rows) == 4
    assert res.quality_summary["exact_duplicates"] == 1
    assert res.quality_summary["conflicting_duplicates"] == 1
    assert all("row_index" in t and "rule" in t and t["reversible"] is True for t in res.transformation_log)

    # Human approves mapping unknown_availability_status -> 'Available'
    status_fix = next(s for s in res.suggested_fixes if s["issue"] == "unknown_availability_status")
    updated = apply_approved_fixes(
        res,
        approved_fix_ids=[status_fix["fix_id"]],
        fix_values={status_fix["fix_id"]: "Available"},
        approved_by="reviewer_alice",
    )
    assert updated.cleaned_rows[0]["availability_status"] == "Available"
    assert updated.dataset_checksum != res.dataset_checksum
    assert any(t.get("approved_by") == "reviewer_alice" for t in updated.transformation_log)


def test_upload_endpoint_extracts_unstructured_document_isolated(tmp_path: Path, monkeypatch):
    import io
    import app as app_module

    monkeypatch.setattr(app_module, "DATASET_DB_PATH", tmp_path / "datasets.db")
    monkeypatch.setattr(app_module, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    app_module._init_dataset_db()
    app_module._ensure_security_tables()

    client = app_module.app.test_client()
    client.post("/api/auth/register", json={"user_id": "doc_user", "password": "Password12345"})
    tok = client.post("/api/auth/login", json={"user_id": "doc_user", "password": "Password12345"}).get_json()["access_token"]
    hdr = {"Authorization": f"Bearer {tok}"}

    content = (
        b"Project: Emerald Heights\n"
        b"Location: Surat, Gujarat\n"
        b"3BHK starting at 1.1 Cr.\n"
        b"Total units: 80\n"
        b"Available units: 20\n"
    )
    res = client.post(
        "/api/upload",
        headers=hdr,
        data={"file": (io.BytesIO(content), "emerald.txt")},
        content_type="multipart/form-data",
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["kind"] == "unstructured_document"
    rec = body["extracted_record"]
    assert rec["project_name"] == "Emerald Heights"
    assert rec["starting_price_inr"] == 11_000_000.0
    assert rec["provenance_locations"]["project_name"] == "line:1"
    assert rec["extraction_method"] == "rule_based_regex"


def test_mixed_cohort_benchmark_comparison_never_blends_populations(tmp_path: Path):
    csv_file = tmp_path / "units_mixed_bm.csv"
    csv_file.write_text(
        "unit_id,project_id,availability_status,price,area_sqft,locality,property_type\n"
        "U1,P1,Available,4000000,1000,Bopal,Residential\n"
        "U2,P2,Available,6000000,1000,Satellite,Residential\n"
        "U3,P3,Available,12000000,1000,SG Highway,Commercial\n",
        encoding="utf-8",
    )
    reg = BenchmarkRegistry()
    reg.add(
        Benchmark(
            metric_name="avg_price_per_sqft",
            value=5000.0,
            unit="INR/sqft",
            category="internal",
            location="Bopal",
            property_type="Residential",
            source="Internal Bopal Q4",
            period="2026-Q4",
            sample_size=25,
            price_basis="transaction",
        )
    )
    reg.add(
        Benchmark(
            metric_name="avg_price_per_sqft",
            value=10000.0,
            unit="INR/sqft",
            category="internal",
            location="SG Highway",
            property_type="Commercial",
            source="Internal SG Commercial Q4",
            period="2026-Q4",
            sample_size=20,
            price_basis="transaction",
        )
    )
    graph = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp_mix"),
        approval_manager=ApprovalManager(storage_path=tmp_path / "app_mix.db"),
        benchmark_registry=reg,
    )
    state = graph.run(
        AgentState(task_id="task_mix_bm", dataset_ids=["ds_mix"], user_query="Compare cohorts"),
        dataset_path=csv_file,
    )
    assert len(state.benchmarks) == 3
    by_cohort = {
        (b["cohort"]["locality"], b["cohort"]["property_type"]): b
        for b in state.benchmarks
    }
    # Bopal Residential: actual 4000 vs benchmark 5000 -> -20.0%
    assert by_cohort[("Bopal", "Residential")]["status"] == "compared"
    assert by_cohort[("Bopal", "Residential")]["difference_pct"] == -20.0
    assert by_cohort[("Bopal", "Residential")]["cohort"]["sample_size"] == 1
    # Satellite Residential: no matching benchmark -> honest missing_benchmark (NOT compared against Bopal!)
    assert by_cohort[("Satellite", "Residential")]["status"] == "missing_benchmark"
    # SG Highway Commercial: actual 12000 vs benchmark 10000 -> +20.0%
    assert by_cohort[("SG Highway", "Commercial")]["status"] == "compared"
    assert by_cohort[("SG Highway", "Commercial")]["difference_pct"] == 20.0


def test_unstructured_document_materializes_versioned_dataset_and_analyzes(tmp_path: Path, monkeypatch):
    import io
    import app as app_module

    monkeypatch.setattr(app_module, "DATASET_DB_PATH", tmp_path / "datasets.db")
    monkeypatch.setattr(app_module, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    wf = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp_doc"),
        approval_manager=ApprovalManager(storage_path=tmp_path / "app_doc.db"),
    )
    monkeypatch.setattr(app_module, "workflow_graph", wf)
    app_module._init_dataset_db()
    app_module._ensure_security_tables()

    client = app_module.app.test_client()
    client.post("/api/auth/register", json={"user_id": "doc_owner", "password": "Password12345"})
    client.post("/api/auth/register", json={"user_id": "doc_other", "password": "Password12345"})
    hdr_owner = {"Authorization": f"Bearer {client.post('/api/auth/login', json={'user_id': 'doc_owner', 'password': 'Password12345'}).get_json()['access_token']}"}
    hdr_other = {"Authorization": f"Bearer {client.post('/api/auth/login', json={'user_id': 'doc_other', 'password': 'Password12345'}).get_json()['access_token']}"}

    content = (
        b"Project: Emerald Heights\n"
        b"Location: Surat, Gujarat\n"
        b"3BHK starting at 1.1 Cr.\n"
        b"Total units: 80\n"
    )  # Intentionally missing Available units to trigger review_fields
    r1 = client.post("/api/upload", headers=hdr_owner, data={"file": (io.BytesIO(content), "emerald.txt")}, content_type="multipart/form-data")
    assert r1.status_code == 200
    b1 = r1.get_json()
    assert b1["version"] == 1
    assert b1["dataset_id"].startswith("ds_")
    assert b1["needs_human_review"] is True
    assert "available_units" in b1["review_fields"]
    assert len(b1["checksum"]) == 64

    # Re-upload increments dataset version
    r2 = client.post("/api/upload", headers=hdr_owner, data={"file": (io.BytesIO(content), "emerald.txt")}, content_type="multipart/form-data")
    assert r2.status_code == 200
    assert r2.get_json()["version"] == 2

    # Cross-user access blocked
    assert client.post("/api/analyze", headers=hdr_other, json={"question": "Summary?", "dataset_id": b1["dataset_id"]}).status_code == 403

    # Owner can analyze the converted dataset directly; workflow blocks publication for human review
    r_an = client.post("/api/analyze", headers=hdr_owner, json={"question": "Summarize project", "dataset_id": b1["dataset_id"]})
    assert r_an.status_code == 200
    an_body = r_an.get_json()
    assert an_body["verification"]["passed"] is False
    assert any("rule-based regex requires human verification" in d for d in an_body["verification"]["discrepancies"])


def test_cleaning_fix_review_approval_sod_versioning_and_audit_api(tmp_path: Path, monkeypatch):
    import io
    import sqlite3
    import app as app_module

    monkeypatch.setattr(app_module, "DATASET_DB_PATH", tmp_path / "datasets.db")
    monkeypatch.setattr(app_module, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    app_module._init_dataset_db()
    app_module._ensure_security_tables()

    client = app_module.app.test_client()
    for uid, role in (("cf_owner", "analyst"), ("cf_owner_approver", "approver"), ("cf_reviewer", "approver")):
        client.post("/api/auth/register", json={"user_id": uid, "password": "StrongPassword123"})
        with sqlite3.connect(tmp_path / "datasets.db") as conn:
            conn.execute("UPDATE users SET role = ? WHERE user_id = ?", (role, uid))
            conn.commit()
    hdr_owner = {"Authorization": f"Bearer {client.post('/api/auth/login', json={'user_id': 'cf_owner', 'password': 'StrongPassword123'}).get_json()['access_token']}"}
    hdr_owner_app = {"Authorization": f"Bearer {client.post('/api/auth/login', json={'user_id': 'cf_owner_approver', 'password': 'StrongPassword123'}).get_json()['access_token']}"}
    hdr_rev = {"Authorization": f"Bearer {client.post('/api/auth/login', json={'user_id': 'cf_reviewer', 'password': 'StrongPassword123'}).get_json()['access_token']}"}

    csv_bytes = b"unit_id,project_id,availability_status,price,area_sqft\nU1,P1,pending_legal,5000000,1000\n"
    r_up = client.post("/api/upload", headers=hdr_owner, data={"file": (io.BytesIO(csv_bytes), "fixes.csv")}, content_type="multipart/form-data")
    assert r_up.status_code == 200
    ds_id = r_up.get_json()["dataset_id"]

    # Owner can inspect suggested fixes
    r_list = client.get(f"/api/datasets/{ds_id}/cleaning-fixes", headers=hdr_owner)
    assert r_list.status_code == 200
    fixes = r_list.get_json()["suggested_fixes"]
    status_fix = next(f for f in fixes if f["issue"] == "unknown_availability_status")

    # Analyst cannot approve/apply cleaning fixes
    assert client.post(
        f"/api/datasets/{ds_id}/cleaning-fixes/apply",
        headers=hdr_owner,
        json={"approved_fix_ids": [status_fix["fix_id"]], "fix_values": {status_fix["fix_id"]: "Available"}},
    ).status_code == 403

    # Approver who OWNS a dataset cannot self-approve their own dataset's fixes (separation of duties)
    r_up2 = client.post("/api/upload", headers=hdr_owner_app, data={"file": (io.BytesIO(csv_bytes), "own.csv")}, content_type="multipart/form-data")
    ds_id_own = r_up2.get_json()["dataset_id"]
    own_fix = client.get(f"/api/datasets/{ds_id_own}/cleaning-fixes", headers=hdr_owner_app).get_json()["suggested_fixes"][0]
    assert client.post(
        f"/api/datasets/{ds_id_own}/cleaning-fixes/apply",
        headers=hdr_owner_app,
        json={"approved_fix_ids": [own_fix["fix_id"]], "fix_values": {own_fix["fix_id"]: "Available"}},
    ).status_code == 403

    # Independent reviewer approves and applies fix -> new dataset version 2 + audit entry
    r_apply = client.post(
        f"/api/datasets/{ds_id}/cleaning-fixes/apply",
        headers=hdr_rev,
        json={
            "approved_fix_ids": [status_fix["fix_id"]],
            "fix_values": {status_fix["fix_id"]: "Available"},
        },
    )
    assert r_apply.status_code == 200
    body = r_apply.get_json()
    assert body["source_version"] == 1
    assert body["new_version"] == 2
    assert body["new_dataset_id"] != ds_id
    assert len(body["checksum"]) == 64
    assert body["audit_entries"][0]["decision"] == "approved"
    assert body["audit_entries"][0]["decided_by"] == "cf_reviewer"

    # Audit history persisted & visible via GET
    r_hist = client.get(f"/api/datasets/{ds_id}/cleaning-fixes", headers=hdr_owner)
    assert len(r_hist.get_json()["audit_history"]) == 1
    assert r_hist.get_json()["audit_history"][0]["new_version"] == 2
