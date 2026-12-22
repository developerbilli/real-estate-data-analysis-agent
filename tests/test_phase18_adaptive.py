"""Tests for Phase 18: Adaptive Real Estate Intelligence (Active Policy Integration, Personalization, Drift & Rollback)."""

from pathlib import Path

from hitl.approval_manager import ApprovalManager
from learning.adaptive_controller import AdaptivePolicyController
from learning.feedback_service import FeedbackLearningService
from learning.offline_rl import (
    CandidatePolicy,
    PolicyRegistry,
    build_historical_decision_dataset,
    evaluate_policy_offline,
    train_offline_policy,
)
from orchestration.checkpointing import DurableCheckpointer
from orchestration.graph import RealEstateWorkflowGraph
from orchestration.state import AgentState


def _setup_controller(tmp_path: Path, mode: str = "active"):
    svc = FeedbackLearningService(
        records_db_path=tmp_path / "lr.db",
        policy_db_path=tmp_path / "lp.db",
    )
    reg = PolicyRegistry(db_path=tmp_path / "reg.db")
    ctrl = AdaptivePolicyController(feedback_service=svc, policy_registry=reg, mode=mode)
    return svc, reg, ctrl


def test_adaptive_controller_uses_active_policy_and_falls_back_to_bandit(tmp_path: Path):
    svc, reg, ctrl = _setup_controller(tmp_path)
    candidates = ["drop_incomplete", "impute_cohort", "contract_validation_and_quarantine"]

    # Before any promoted policy exists, falls back to contextual bandit
    choice_fb = ctrl.choose_strategy("data_cleaning", "inventory_risk", candidates, tenant_id="org_a")
    assert choice_fb["source"] == "bandit_fallback"
    assert choice_fb["selected_action"] in candidates

    # Promote an approved safe policy v2 using disjoint dataset versions (1=train, 2=eval)
    for ver in (1, 2):
        for i in range(4):
            d_bad = svc.record_decision(
                decision_id=f"bad_v{ver}_{i}",
                dataset_version=ver,
                business_objective="inventory_risk",
                domain="data_cleaning",
                context={"context_key": "inventory_risk"},
                selected_action={"cleaning_strategy": "drop_incomplete"},
                available_actions=candidates,
                propensity=0.5,
                tenant_id="org_a",
            )
            svc.record_verification_outcome(d_bad.decision_id, passed=False, data_quality_score=0.2, hard_constraint_violated=True)

            d_ok = svc.record_decision(
                decision_id=f"ok_v{ver}_{i}",
                dataset_version=ver,
                business_objective="inventory_risk",
                domain="data_cleaning",
                context={"context_key": "inventory_risk"},
                selected_action={"cleaning_strategy": "contract_validation_and_quarantine"},
                available_actions=candidates,
                propensity=0.5,
                tenant_id="org_a",
            )
            svc.record_verification_outcome(d_ok.decision_id, passed=True, data_quality_score=0.95)
            svc.record_business_outcome(d_ok.decision_id, observed=True, outcome_score=0.9)

    from learning.offline_rl import split_decisions_grouped

    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train_ds, eval_ds = split_decisions_grouped(ds.decisions, train_ratio=0.5)
    baseline = CandidatePolicy(version="base_v1", domain="data_cleaning", default_action="drop_incomplete")
    cand_v2 = train_offline_policy(train_ds, "data_cleaning", "clean_v2", default_action="contract_validation_and_quarantine")
    ev = evaluate_policy_offline(cand_v2, baseline, eval_ds, reward_model_decisions=train_ds)
    reg.register_candidate(cand_v2, ev, evaluation_decisions=eval_ds)
    reg.approve_policy("data_cleaning", "clean_v2", approved_by="admin1", approver_role="admin")
    reg.activate_policy("data_cleaning", "clean_v2", actor="admin1")

    choice_active = ctrl.choose_strategy("data_cleaning", "inventory_risk", candidates, tenant_id="org_a")
    assert choice_active["source"] == "active_policy"
    assert choice_active["policy_version"] == "clean_v2"
    assert choice_active["selected_action"] == "contract_validation_and_quarantine"


def test_drift_monitoring_and_automatic_rollback(tmp_path: Path):
    svc, reg, ctrl = _setup_controller(tmp_path)
    from learning.offline_rl import split_decisions_grouped

    # Seed good historical data across disjoint dataset versions (1=train, 2=eval) to approve v1 and v2
    for ver in (1, 2):
        for i in range(4):
            d_b = svc.record_decision(
                decision_id=f"b_v{ver}_{i}", dataset_version=ver, business_objective="obj",
                domain="data_cleaning", context={"context_key": "obj"},
                selected_action={"cleaning_strategy": "drop_incomplete"},
                available_actions=["drop_incomplete", "preserve"], propensity=0.5,
            )
            svc.record_verification_outcome(d_b.decision_id, passed=False, data_quality_score=0.2, hard_constraint_violated=True)

            d_g = svc.record_decision(
                decision_id=f"g_v{ver}_{i}", dataset_version=ver, business_objective="obj",
                domain="data_cleaning", context={"context_key": "obj"},
                selected_action={"cleaning_strategy": "preserve"},
                available_actions=["drop_incomplete", "preserve"], propensity=0.5,
            )
            svc.record_verification_outcome(d_g.decision_id, passed=True, data_quality_score=0.95)

    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train_ds, eval_ds = split_decisions_grouped(ds.decisions, train_ratio=0.5)
    base = CandidatePolicy(version="base_v0", domain="data_cleaning", default_action="drop_incomplete")
    v1 = CandidatePolicy(version="v1", domain="data_cleaning", default_action="preserve")
    v2 = CandidatePolicy(version="v2", domain="data_cleaning", default_action="preserve")
    reg.register_candidate(v1, evaluate_policy_offline(v1, base, eval_ds, reward_model_decisions=train_ds), evaluation_decisions=eval_ds)
    reg.approve_policy("data_cleaning", "v1", approved_by="admin1", approver_role="admin")
    reg.activate_policy("data_cleaning", "v1", actor="admin1")
    reg.register_candidate(v2, evaluate_policy_offline(v2, base, eval_ds, reward_model_decisions=train_ds), evaluation_decisions=eval_ds)
    reg.approve_policy("data_cleaning", "v2", approved_by="admin1", approver_role="admin")
    reg.activate_policy("data_cleaning", "v2", actor="admin1")
    assert reg.get_active_policy("data_cleaning").version == "v2"

    # Simulate sudden safety violation drift under v2
    for i in range(5):
        dd = svc.record_decision(
            decision_id=f"drift_{i}", dataset_version=3, business_objective="obj",
            domain="data_cleaning", context={"context_key": "obj"},
            selected_action={"cleaning_strategy": "preserve"},
            available_actions=["drop_incomplete", "preserve"], propensity=1.0,
            policy_version="v2",
        )
        svc.record_verification_outcome(dd.decision_id, passed=False, data_quality_score=0.1, hard_constraint_violated=True)

    result = ctrl.promote_or_rollback_on_drift(
        domain="data_cleaning",
        fallback_version="v1",
        actor="drift_monitor",
        baseline_mean_reward=0.6,
        window_size=5,
    )
    assert result["drift_report"]["drift_detected"] is True
    assert result["drift_report"]["recommended_action"] == "rollback"
    assert result["rolled_back"] is True
    assert result["active_policy_version"] == "v1"
    assert reg.get_active_policy("data_cleaning").version == "v1"


def test_phase18_canonical_workflow_personalization_and_metadata(tmp_path: Path):
    svc, reg, ctrl = _setup_controller(tmp_path)
    csv_file = tmp_path / "units_p18.csv"
    csv_file.write_text(
        "unit_id,project_id,availability_status,price,area_sqft,locality\n"
        "U1,P1,Available,5000000,1000,Bopal\n"
        "U2,P1,Sold,6500000,1200,Satellite\n",
        encoding="utf-8",
    )
    graph = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp"),
        approval_manager=ApprovalManager(storage_path=tmp_path / "app.db"),
        feedback_service=svc,
        adaptive_controller=ctrl,
    )
    state = graph.run(
        AgentState(task_id="task_p18", dataset_ids=["ds_p18"], user_query="Assess unsold inventory"),
        dataset_path=csv_file,
        requested_by="dev_corp",
        business_objective="reduce_unsold_inventory",
    )
    assert state.policy_metadata is not None
    assert state.policy_metadata["source"] in ("active_policy", "bandit_fallback")
    assert state.policy_metadata["tenant_id"] == "dev_corp"
    ds = svc.export_learning_dataset(tenant_id="dev_corp", only_with_feedback=True)
    assert len(ds) == 1
    assert ds[0]["business_objective"] == "reduce_unsold_inventory"


def test_phase18_policy_governance_api_isolated(tmp_path: Path, monkeypatch):
    import sqlite3
    import app as app_module

    monkeypatch.setattr(app_module, "DATASET_DB_PATH", tmp_path / "datasets.db")
    svc = FeedbackLearningService(records_db_path=tmp_path / "lr.db", policy_db_path=tmp_path / "lp.db")
    reg = PolicyRegistry(db_path=tmp_path / "reg.db")
    ctrl = AdaptivePolicyController(feedback_service=svc, policy_registry=reg)
    monkeypatch.setattr(app_module, "feedback_service", svc)
    monkeypatch.setattr(app_module, "policy_registry", reg)
    monkeypatch.setattr(app_module, "adaptive_controller", ctrl)
    app_module._init_dataset_db()
    app_module._ensure_security_tables()

    client = app_module.app.test_client()
    client.post("/api/auth/register", json={"user_id": "p18_analyst", "password": "Password12345"})
    client.post("/api/auth/register", json={"user_id": "p18_admin", "password": "Password12345"})
    with sqlite3.connect(tmp_path / "datasets.db") as conn:
        conn.execute("UPDATE users SET role = 'admin' WHERE user_id = 'p18_admin'")
        conn.commit()
    hdr_analyst = {"Authorization": f"Bearer {client.post('/api/auth/login', json={'user_id': 'p18_analyst', 'password': 'Password12345'}).get_json()['access_token']}"}
    hdr_admin = {"Authorization": f"Bearer {client.post('/api/auth/login', json={'user_id': 'p18_admin', 'password': 'Password12345'}).get_json()['access_token']}"}

    # Analyst forbidden from policy governance
    assert client.get("/api/policies/data_cleaning/status", headers=hdr_analyst).status_code == 403
    assert client.post("/api/policies/data_cleaning/promote", headers=hdr_analyst, json={"version": "v1"}).status_code == 403

    from learning.offline_rl import split_decisions_grouped

    # Seed evaluated candidate policies across disjoint dataset versions (1=train, 2=eval)
    for ver in (1, 2):
        for i in range(3):
            db = svc.record_decision(decision_id=f"pb_v{ver}_{i}", dataset_version=ver, business_objective="o", domain="data_cleaning", context={"context_key": "o"}, selected_action={"cleaning_strategy": "drop"}, available_actions=["drop", "keep"], propensity=0.5)
            svc.record_verification_outcome(db.decision_id, passed=False, data_quality_score=0.2, hard_constraint_violated=True)
            dg = svc.record_decision(decision_id=f"pg_v{ver}_{i}", dataset_version=ver, business_objective="o", domain="data_cleaning", context={"context_key": "o"}, selected_action={"cleaning_strategy": "keep"}, available_actions=["drop", "keep"], propensity=0.5)
            svc.record_verification_outcome(dg.decision_id, passed=True, data_quality_score=0.95)
    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train_ds, eval_ds = split_decisions_grouped(ds.decisions, train_ratio=0.5)
    base = CandidatePolicy(version="v0", domain="data_cleaning", default_action="drop")
    v1 = CandidatePolicy(version="v1", domain="data_cleaning", default_action="keep")
    v2 = CandidatePolicy(version="v2", domain="data_cleaning", default_action="keep")
    reg.register_candidate(v1, evaluate_policy_offline(v1, base, eval_ds, reward_model_decisions=train_ds), evaluation_decisions=eval_ds)
    reg.register_candidate(v2, evaluate_policy_offline(v2, base, eval_ds, reward_model_decisions=train_ds), evaluation_decisions=eval_ds)

    # Admin promotes v1 then v2, checks status, rolls back to v1
    assert client.post("/api/policies/data_cleaning/promote", headers=hdr_admin, json={"version": "v1"}).status_code == 200
    assert client.post("/api/policies/data_cleaning/promote", headers=hdr_admin, json={"version": "v2"}).status_code == 200
    res_status = client.get("/api/policies/data_cleaning/status", headers=hdr_admin)
    assert res_status.status_code == 200
    assert res_status.get_json()["active_policy"]["version"] == "v2"

    res_rb = client.post("/api/policies/data_cleaning/rollback", headers=hdr_admin, json={"target_version": "v1", "reason": "Test rollback"})
    assert res_rb.status_code == 200
    assert res_rb.get_json()["policy"]["version"] == "v1"



def test_policy_specific_baseline_min_samples_ci_and_check_drift_endpoint(tmp_path: Path, monkeypatch):
    import sqlite3
    import app as app_module

    monkeypatch.setattr(app_module, "DATASET_DB_PATH", tmp_path / "datasets.db")
    svc = FeedbackLearningService(records_db_path=tmp_path / "lr2.db", policy_db_path=tmp_path / "lp2.db")
    reg = PolicyRegistry(db_path=tmp_path / "reg2.db")
    ctrl = AdaptivePolicyController(feedback_service=svc, policy_registry=reg, mode="active")
    monkeypatch.setattr(app_module, "feedback_service", svc)
    monkeypatch.setattr(app_module, "policy_registry", reg)
    monkeypatch.setattr(app_module, "adaptive_controller", ctrl)
    app_module._init_dataset_db()
    app_module._ensure_security_tables()

    from learning.offline_rl import split_decisions_grouped

    # Seed approved v1 and v2 across disjoint dataset versions (1=train, 2=eval)
    for ver in (1, 2):
        for i in range(4):
            db = svc.record_decision(decision_id=f"cb_v{ver}_{i}", dataset_version=ver, business_objective="o", domain="data_cleaning", context={"context_key": "o"}, selected_action={"cleaning_strategy": "drop"}, available_actions=["drop", "keep"], propensity=0.5)
            svc.record_verification_outcome(db.decision_id, passed=False, data_quality_score=0.2, hard_constraint_violated=True)
            dg = svc.record_decision(decision_id=f"cg_v{ver}_{i}", dataset_version=ver, business_objective="o", domain="data_cleaning", context={"context_key": "o"}, selected_action={"cleaning_strategy": "keep"}, available_actions=["drop", "keep"], propensity=0.5)
            svc.record_verification_outcome(dg.decision_id, passed=True, data_quality_score=0.95)
            svc.record_recommendation_feedback(dg.decision_id, accepted=True, submitted_by="u", tenant_id="default")
    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train_ds, eval_ds = split_decisions_grouped(ds.decisions, train_ratio=0.5)
    base = CandidatePolicy(version="v0", domain="data_cleaning", default_action="drop")
    v1 = CandidatePolicy(version="v1", domain="data_cleaning", default_action="keep")
    v2 = CandidatePolicy(version="v2", domain="data_cleaning", default_action="keep")
    reg.register_candidate(v1, evaluate_policy_offline(v1, base, eval_ds, reward_model_decisions=train_ds), actor="trainer", evaluation_decisions=eval_ds)
    reg.approve_policy("data_cleaning", "v1", approved_by="admin1", approver_role="admin")
    reg.activate_policy("data_cleaning", "v1", actor="admin1")
    reg.register_candidate(v2, evaluate_policy_offline(v2, base, eval_ds, reward_model_decisions=train_ds), actor="trainer", evaluation_decisions=eval_ds)
    reg.approve_policy("data_cleaning", "v2", approved_by="admin1", approver_role="admin")
    reg.activate_policy("data_cleaning", "v2", actor="admin1")

    # 3 failures < min_window_samples=5 must NOT roll back
    for i in range(3):
        dd = svc.record_decision(decision_id=f"small_{i}", dataset_version=3, business_objective="o", domain="data_cleaning", context={"context_key": "o"}, selected_action={"cleaning_strategy": "keep"}, available_actions=["drop", "keep"], propensity=1.0, policy_version="v2")
        svc.record_verification_outcome(dd.decision_id, passed=False, data_quality_score=0.1, hard_constraint_violated=True)
    rep_small = ctrl.monitor_policy_drift("data_cleaning", min_window_samples=5)
    assert rep_small.baseline_source == "policy_eval:v2:snips"
    assert rep_small.confidence_confirmed is False
    assert rep_small.recommended_action == "keep"

    # Add 2 more failures -> 5/5 >= min_window_samples=5 -> confirmed rollback via /check-drift endpoint
    for i in range(2):
        dd = svc.record_decision(decision_id=f"confirm_{i}", dataset_version=3, business_objective="o", domain="data_cleaning", context={"context_key": "o"}, selected_action={"cleaning_strategy": "keep"}, available_actions=["drop", "keep"], propensity=1.0, policy_version="v2")
        svc.record_verification_outcome(dd.decision_id, passed=False, data_quality_score=0.1, hard_constraint_violated=True)

    client = app_module.app.test_client()
    client.post("/api/auth/register", json={"user_id": "drift_admin", "password": "Password12345"})
    with sqlite3.connect(tmp_path / "datasets.db") as conn:
        conn.execute("UPDATE users SET role = 'admin' WHERE user_id = 'drift_admin'")
        conn.commit()
    hdr = {"Authorization": f"Bearer {client.post('/api/auth/login', json={'user_id': 'drift_admin', 'password': 'Password12345'}).get_json()['access_token']}"}
    res = client.post("/api/policies/data_cleaning/check-drift", headers=hdr, json={"min_window_samples": 5})
    assert res.status_code == 200
    body = res.get_json()
    assert body["drift_report"]["confidence_confirmed"] is True
    assert body["drift_report"]["baseline_source"] == "policy_eval:v2:snips"
    assert body["rolled_back"] is True
    assert body["active_policy_version"] == "v1"
    assert reg.get_active_policy("data_cleaning").version == "v1"


def test_tenant_vs_global_policy_isolation_and_rbac(tmp_path: Path):
    import pytest

    svc = FeedbackLearningService(records_db_path=tmp_path / "iso_lr.db", policy_db_path=tmp_path / "iso_lp.db")
    reg = PolicyRegistry(db_path=tmp_path / "iso_reg.db")
    ctrl = AdaptivePolicyController(feedback_service=svc, policy_registry=reg, mode="active")

    from learning.offline_rl import split_decisions_grouped

    # Seed good decisions across disjoint dataset versions (1=train, 2=eval) for tenant_a and tenant_b
    for tenant in ("tenant_a", "tenant_b"):
        for ver in (1, 2):
            for i in range(4):
                db = svc.record_decision(
                    decision_id=f"{tenant}_b_v{ver}_{i}", dataset_version=ver, business_objective="o",
                    domain="data_cleaning", context={"context_key": "o"},
                    selected_action={"cleaning_strategy": "drop"},
                    available_actions=["drop", "keep"], propensity=0.5, tenant_id=tenant,
                )
                svc.record_verification_outcome(db.decision_id, passed=False, data_quality_score=0.2, hard_constraint_violated=True)
                dg = svc.record_decision(
                    decision_id=f"{tenant}_g_v{ver}_{i}", dataset_version=ver, business_objective="o",
                    domain="data_cleaning", context={"context_key": "o"},
                    selected_action={"cleaning_strategy": "keep"},
                    available_actions=["drop", "keep"], propensity=0.5, tenant_id=tenant,
                )
                svc.record_verification_outcome(dg.decision_id, passed=True, data_quality_score=0.95)

    ds_all = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train_ds, eval_ds = split_decisions_grouped(ds_all.decisions, train_ratio=0.5)
    base = CandidatePolicy(version="base", domain="data_cleaning", default_action="drop")
    global_pol = CandidatePolicy(version="glob_v1", domain="data_cleaning", default_action="keep")
    tenant_a_pol = CandidatePolicy(version="ta_v1", domain="data_cleaning", default_action="keep")

    ev_glob = evaluate_policy_offline(global_pol, base, eval_ds, reward_model_decisions=train_ds)
    ev_ta = evaluate_policy_offline(tenant_a_pol, base, eval_ds, reward_model_decisions=train_ds)
    reg.register_candidate(global_pol, ev_glob, actor="trainer", evaluation_decisions=eval_ds)
    reg.register_candidate(tenant_a_pol, ev_ta, actor="trainer", tenant_id="tenant_a", evaluation_decisions=eval_ds)

    # Non-admin approver CANNOT approve global policy or another tenant's policy
    with pytest.raises(PermissionError, match="Global policy"):
        reg.approve_policy("data_cleaning", "glob_v1", approved_by="app_a", approver_role="approver", actor_tenant_id="tenant_a")
    with pytest.raises(PermissionError, match="Cannot manage policy"):
        reg.approve_policy("data_cleaning", "ta_v1", approved_by="app_b", approver_role="approver", tenant_id="tenant_a", actor_tenant_id="tenant_b")

    # Admin activates global; tenant_a approver activates tenant_a policy
    reg.approve_policy("data_cleaning", "glob_v1", approved_by="super_admin", approver_role="admin")
    reg.activate_policy("data_cleaning", "glob_v1", actor="super_admin", approver_role="admin")
    reg.approve_policy("data_cleaning", "ta_v1", approved_by="app_a", approver_role="approver", tenant_id="tenant_a", actor_tenant_id="tenant_a")
    reg.activate_policy("data_cleaning", "ta_v1", actor="app_a", tenant_id="tenant_a", approver_role="approver", actor_tenant_id="tenant_a")

    # Tenant A gets tenant-specific policy; Tenant B falls back to global
    pol_a, scope_a, eff_a = reg.get_effective_policy("data_cleaning", tenant_id="tenant_a")
    pol_b, scope_b, eff_b = reg.get_effective_policy("data_cleaning", tenant_id="tenant_b")
    assert pol_a.version == "ta_v1" and scope_a == "tenant" and eff_a == "tenant_a"
    assert pol_b.version == "glob_v1" and scope_b == "global" and eff_b == "__global__"

    # Tenant B safety failures must NOT pollute Tenant A's drift report
    for i in range(6):
        df = svc.record_decision(
            decision_id=f"tb_fail_{i}", dataset_version=2, business_objective="o",
            domain="data_cleaning", context={"context_key": "o"},
            selected_action={"cleaning_strategy": "keep"},
            available_actions=["drop", "keep"], propensity=1.0,
            tenant_id="tenant_b", policy_version="ta_v1",
        )
        svc.record_verification_outcome(df.decision_id, passed=False, data_quality_score=0.1, hard_constraint_violated=True)

    drift_a = ctrl.monitor_policy_drift("data_cleaning", tenant_id="tenant_a", min_window_samples=5)
    assert drift_a.policy_scope == "tenant"
    assert drift_a.sample_count == 0
    assert drift_a.drift_detected is False


def test_shadow_recommendation_never_receives_baseline_outcome(tmp_path: Path):
    from learning.offline_rl import summarize_shadow_vs_executed

    csv_file = tmp_path / "units_shadow_sep.csv"
    csv_file.write_text(
        "unit_id,project_id,availability_status,price,area_sqft,locality,property_type\n"
        "U1,P1,Available,4000000,1000,Bopal,Residential\n"
        "U2,P1,Sold,5000000,1000,Bopal,Residential\n"
        "U3,P1,Available,6000000,1000,Bopal,Residential\n"
        "U4,P1,Available,,1000,Bopal,Residential\n",
        encoding="utf-8",
    )
    svc = FeedbackLearningService(records_db_path=tmp_path / "ss_lr.db", policy_db_path=tmp_path / "ss_lp.db")
    reg = PolicyRegistry(db_path=tmp_path / "ss_reg.db")
    # Promote an active policy recommending 'impute_cohort', then run controller in shadow mode
    cand = CandidatePolicy(version="imp_sh_v1", domain="data_cleaning", default_action="impute_cohort")
    fake_base = CandidatePolicy(version="b0", domain="data_cleaning", default_action="contract_validation_and_quarantine")
    dummy_decisions = []
    for i in range(6):
        # Create a separate seed store so our real store ONLY has the shadow run
        pass
    from learning.offline_rl import split_decisions_grouped

    seed_svc = FeedbackLearningService(records_db_path=tmp_path / "seed_lr.db", policy_db_path=tmp_path / "seed_lp.db")
    for ver in (1, 2):
        for i in range(3):
            db = seed_svc.record_decision(
                decision_id=f"sb_v{ver}_{i}", dataset_version=ver, business_objective="o",
                domain="data_cleaning", context={"context_key": "o"},
                selected_action={"cleaning_strategy": "contract_validation_and_quarantine"},
                available_actions=["impute_cohort", "contract_validation_and_quarantine"],
                propensity=0.5,
            )
            seed_svc.record_verification_outcome(db.decision_id, passed=False, data_quality_score=0.2, hard_constraint_violated=True)
            d = seed_svc.record_decision(
                decision_id=f"s_v{ver}_{i}", dataset_version=ver, business_objective="o",
                domain="data_cleaning", context={"context_key": "o"},
                selected_action={"cleaning_strategy": "impute_cohort"},
                available_actions=["impute_cohort", "contract_validation_and_quarantine"],
                propensity=0.5,
            )
            seed_svc.record_verification_outcome(d.decision_id, passed=True, data_quality_score=0.95)
    seed_ds = build_historical_decision_dataset(seed_svc.store, domain="data_cleaning")
    train_s, eval_s = split_decisions_grouped(seed_ds.decisions, train_ratio=0.5)
    ev = evaluate_policy_offline(cand, fake_base, eval_s, reward_model_decisions=train_s, min_ess=2.0)
    reg.register_candidate(cand, ev, actor="trainer", evaluation_decisions=eval_s)
    reg.approve_policy("data_cleaning", "imp_sh_v1", approved_by="admin1", approver_role="admin")
    reg.activate_policy("data_cleaning", "imp_sh_v1", actor="admin1")

    ctrl = AdaptivePolicyController(feedback_service=svc, policy_registry=reg, mode="shadow")
    graph = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp_ss"),
        approval_manager=ApprovalManager(storage_path=tmp_path / "app_ss.db"),
        feedback_service=svc,
        adaptive_controller=ctrl,
    )
    graph.run(
        AgentState(task_id="task_shadow_sep", dataset_ids=["ds_ss"], user_query="Analyze"),
        dataset_path=csv_file,
        requested_by="alice",
        business_objective="o",
    )

    rec = svc.store.get("dec_task_shadow_sep")
    assert rec.execution_mode == "shadow"
    assert rec.executed_action["cleaning_strategy"] == "contract_validation_and_quarantine"
    assert rec.selected_action["cleaning_strategy"] == "contract_validation_and_quarantine"
    assert rec.shadow_recommended_action["cleaning_strategy"] == "impute_cohort"
    assert rec.shadow_policy_version == "imp_sh_v1"
    assert rec.shadow_propensity == 1.0

    # Offline RL dataset contains ONLY the executed baseline action — never impute_cohort
    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    assert len(ds.decisions) == 1
    assert ds.decisions[0].logged_action == "contract_validation_and_quarantine"

    # Coverage summary flags impute_cohort as having ZERO executed outcome data
    cov = summarize_shadow_vs_executed(svc.store, domain="data_cleaning")
    assert cov["shadow_decisions"] == 1
    assert cov["agreement_rate"] == 0.0
    assert cov["unobserved_shadow_actions"] == ["impute_cohort"]
    assert any("ZERO executed outcome records" in w for w in cov["warnings"])


def test_workflow_passes_tenant_id_to_drift_monitoring(tmp_path: Path):
    csv_file = tmp_path / "units_td.csv"
    csv_file.write_text(
        "unit_id,project_id,availability_status,price,area_sqft,locality\n"
        "U1,P1,Available,5000000,1000,Bopal\n"
        "U2,P1,Sold,6500000,1200,Satellite\n",
        encoding="utf-8",
    )
    svc, reg, ctrl = _setup_controller(tmp_path, mode="shadow")
    graph = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp_td"),
        approval_manager=ApprovalManager(storage_path=tmp_path / "app_td.db"),
        feedback_service=svc,
        adaptive_controller=ctrl,
    )
    state = graph.run(
        AgentState(task_id="task_td", dataset_ids=["ds_td"], user_query="Analyze"),
        dataset_path=csv_file,
        requested_by="acme_realty",
        business_objective="reduce_unsold",
    )
    dr = state.policy_metadata["drift_check"]["drift_report"]
    assert dr["tenant_id"] == "acme_realty"
    assert dr["policy_scope"] == "tenant"
