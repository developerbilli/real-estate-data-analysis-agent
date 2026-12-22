"""Tests for Phase 16: Feedback & Preference Learning, Analyst Corrections, Learning Dataset & Contextual Bandits."""

import random
from pathlib import Path

import pytest

from hitl.approval_manager import ApprovalManager
from learning.decision_record import FeedbackEvent, LearningRecord, LearningRecordStore
from learning.feedback_service import FeedbackLearningService
from learning.policy_bandit import BoundedPolicyLearner, scoped_context_key
from orchestration.checkpointing import DurableCheckpointer
from orchestration.graph import RealEstateWorkflowGraph
from orchestration.state import AgentState


def test_append_only_feedback_events_and_learning_dataset(tmp_path: Path):
    store = LearningRecordStore(db_path=tmp_path / "rec.db")
    rec = LearningRecord(
        decision_id="dec_p16_1",
        dataset_version=2,
        business_objective="inventory_risk_analysis",
        tenant_id="company_a",
        domain="data_cleaning",
        available_actions=["drop_incomplete", "impute_cohort", "preserve_and_exclude"],
        propensity=0.8667,
        context={"missing_price_pct": 15.0},
        selected_action={"cleaning_strategy": "impute_cohort"},
        policy_version="bandit_policy_v1",
    )
    store.save(rec)

    # Propensity validation
    with pytest.raises(ValueError):
        store.save(
            LearningRecord(
                decision_id="dec_bad_prop",
                dataset_version=1,
                business_objective="obj",
                propensity=1.5,
            )
        )

    # Append-only feedback events on the decision
    store.append_feedback(
        FeedbackEvent(
            decision_id="dec_p16_1",
            event_type="verification_outcome",
            tenant_id="company_a",
            submitted_by="independent_verifier",
            payload={"passed": True, "data_quality_score": 0.92},
        )
    )
    store.append_feedback(
        FeedbackEvent(
            decision_id="dec_p16_1",
            event_type="recommendation_accepted",
            tenant_id="company_a",
            submitted_by="analyst_a",
            payload={"notes": "Helpful breakdown"},
        )
    )
    store.append_feedback(
        FeedbackEvent(
            decision_id="dec_p16_1",
            event_type="analyst_correction",
            tenant_id="company_a",
            submitted_by="analyst_a",
            payload={"field_name": "price", "original_value": 5000000, "corrected_value": 5200000, "verified": True},
        )
    )
    store.append_feedback(
        FeedbackEvent(
            decision_id="dec_p16_1",
            event_type="business_outcome",
            tenant_id="company_a",
            submitted_by="manager_a",
            payload={"observed": True, "outcome_score": 0.85},
        )
    )

    dataset = store.build_learning_dataset(domain="data_cleaning", tenant_id="company_a", only_with_feedback=True)
    assert len(dataset) == 1
    row = dataset[0]
    assert row["propensity"] == 0.8667
    assert row["verification"]["passed"] is True
    assert row["human_feedback"]["accepted"] is True
    assert row["human_feedback"]["correction_required"] is True
    assert len(row["corrections"]) == 1
    assert row["business_outcome"]["observed"] is True
    assert row["event_count"] == 4

    # Other tenant sees nothing
    assert store.build_learning_dataset(tenant_id="company_b") == []


def test_feedback_service_preference_tenant_isolation_and_safety_gate(tmp_path: Path):
    svc = FeedbackLearningService(
        records_db_path=tmp_path / "rec.db",
        policy_db_path=tmp_path / "pol.db",
    )

    # Company A accepts high_inventory recommendations; Company B rejects them
    dec_a = svc.record_decision(
        dataset_version=1,
        business_objective="portfolio_review",
        domain="recommendation_ranking",
        context={"context_key": "portfolio_review"},
        selected_action={"recommendation_type": "high_inventory"},
        tenant_id="company_a",
    )
    dec_b = svc.record_decision(
        dataset_version=1,
        business_objective="portfolio_review",
        domain="recommendation_ranking",
        context={"context_key": "portfolio_review"},
        selected_action={"recommendation_type": "high_inventory"},
        tenant_id="company_b",
    )

    svc.record_recommendation_feedback(dec_a.decision_id, accepted=True, submitted_by="u_a", tenant_id="company_a")
    svc.record_recommendation_feedback(dec_b.decision_id, accepted=False, submitted_by="u_b", tenant_id="company_b")

    # Cross-tenant feedback is strictly blocked
    with pytest.raises(PermissionError):
        svc.record_recommendation_feedback(dec_a.decision_id, accepted=False, submitted_by="evil", tenant_id="company_b")

    recs = [
        {"recommendation_type": "premium_locality", "recommendation": "Focus on premium localities."},
        {"recommendation_type": "high_inventory", "recommendation": "Reduce high unsold inventory."},
    ]
    ranked_a = svc.rank_recommendations(recs, "portfolio_review", tenant_id="company_a")
    ranked_b = svc.rank_recommendations(recs, "portfolio_review", tenant_id="company_b")
    assert ranked_a[0]["recommendation_type"] == "high_inventory"
    assert ranked_b[0]["recommendation_type"] == "premium_locality"

    # Hard safety gate: accepting a decision that FAILED verification must NOT boost its score
    dec_unsafe = svc.record_decision(
        dataset_version=1,
        business_objective="cleaning",
        domain="data_cleaning",
        context={"context_key": "missing_30pct"},
        selected_action={"cleaning_strategy": "unsafe_impute"},
        tenant_id="company_a",
    )
    svc.record_verification_outcome(dec_unsafe.decision_id, passed=False, data_quality_score=0.3, hard_constraint_violated=True)
    svc.record_recommendation_feedback(dec_unsafe.decision_id, accepted=True, submitted_by="u_a", tenant_id="company_a")

    scores = svc.learner.get_action_scores(
        "data_cleaning",
        scoped_context_key("company_a", "missing_30pct"),
        ["unsafe_impute", "preserve_and_exclude"],
    )
    assert scores["unsafe_impute"]["score"] < 0.0


def test_contextual_bandit_seeded_selection_and_validation(tmp_path: Path):
    learner = BoundedPolicyLearner(db_path=tmp_path / "bandit.db")
    with pytest.raises(ValueError):
        learner.select_action_with_propensity("d", "c", ["a", "b"], epsilon=1.5)
    with pytest.raises(ValueError):
        learner.record_outcome("d", "c", "a", verified_reward=float("nan"))

    rng = random.Random(42)
    action, prop = learner.select_action_with_propensity("data_cleaning", "ctx", ["a", "b", "c"], epsilon=0.3, rng=rng)
    assert action in ("a", "b", "c")
    assert 0.0 < prop <= 1.0

    # Verify verified analyst correction penalizes faulty action
    svc = FeedbackLearningService(
        records_db_path=tmp_path / "r2.db",
        policy_db_path=tmp_path / "p2.db",
    )
    sel = svc.select_action("data_cleaning", "ctx1", ["impute", "preserve"], tenant_id="t1", epsilon=0.0)
    assert sel["propensity"] == 1.0
    dec = svc.record_decision(
        dataset_version=1,
        business_objective="ctx1",
        domain="data_cleaning",
        context={"context_key": "ctx1"},
        selected_action={"cleaning_strategy": "impute"},
        available_actions=sel["available_actions"],
        propensity=sel["propensity"],
        tenant_id="t1",
    )
    svc.record_analyst_correction(
        decision_id=dec.decision_id,
        field_name="price",
        original_value=100,
        corrected_value=200,
        reason="Cohort mismatch",
        submitted_by="senior_analyst",
        tenant_id="t1",
        verified=True,
    )
    assert svc.learner.select_best_action("data_cleaning", scoped_context_key("t1", "ctx1"), ["impute", "preserve"]) == "preserve"


def test_phase16_workflow_auto_records_decision_and_verification(tmp_path: Path):
    csv_file = tmp_path / "units_p16.csv"
    csv_file.write_text(
        "unit_id,project_id,availability_status,price,area_sqft,locality\n"
        "U1,P1,Available,5000000,1000,Bopal\n"
        "U2,P1,Sold,6500000,1200,Satellite\n",
        encoding="utf-8",
    )
    svc = FeedbackLearningService(
        records_db_path=tmp_path / "wf_rec.db",
        policy_db_path=tmp_path / "wf_pol.db",
    )
    graph = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp"),
        approval_manager=ApprovalManager(storage_path=tmp_path / "app.db"),
        feedback_service=svc,
    )
    state = graph.run(
        AgentState(task_id="task_p16_wf", dataset_ids=["ds_p16"], user_query="Analyze inventory"),
        dataset_path=csv_file,
        requested_by="alice",
    )
    assert state.verification_result["passed"] is True

    ds = svc.export_learning_dataset(tenant_id="alice", only_with_feedback=True)
    assert len(ds) == 1
    assert ds[0]["decision_id"] == "dec_task_p16_wf"
    assert ds[0]["verification"]["passed"] is True
    assert svc.summary(tenant_id="alice")["total_decisions"] == 1


def test_phase16_flask_feedback_endpoints_isolated(tmp_path: Path, monkeypatch):
    import sqlite3
    import app as app_module

    monkeypatch.setattr(app_module, "DATASET_DB_PATH", tmp_path / "datasets.db")
    monkeypatch.setattr(app_module, "feedback_service", FeedbackLearningService(
        records_db_path=tmp_path / "lr.db",
        policy_db_path=tmp_path / "lp.db",
    ))
    app_module._init_dataset_db()
    app_module._ensure_security_tables()

    client = app_module.app.test_client()
    client.post("/api/auth/register", json={"user_id": "p16_alice", "password": "StrongPassword123"})
    client.post("/api/auth/register", json={"user_id": "p16_bob", "password": "StrongPassword123"})
    tok_a = client.post("/api/auth/login", json={"user_id": "p16_alice", "password": "StrongPassword123"}).get_json()["access_token"]
    tok_b = client.post("/api/auth/login", json={"user_id": "p16_bob", "password": "StrongPassword123"}).get_json()["access_token"]
    hdr_a = {"Authorization": f"Bearer {tok_a}"}
    hdr_b = {"Authorization": f"Bearer {tok_b}"}

    # Unauthenticated rejected
    assert client.get("/api/feedback/dataset").status_code == 401

    dec = app_module.feedback_service.record_decision(
        dataset_version=1,
        business_objective="pricing",
        domain="recommendation_ranking",
        context={"context_key": "pricing"},
        selected_action={"recommendation_type": "review_pricing"},
        tenant_id="p16_alice",
    )

    # Bob cannot submit feedback on Alice's decision
    assert client.post(
        "/api/feedback/recommendations",
        headers=hdr_b,
        json={"decision_id": dec.decision_id, "accepted": False},
    ).status_code == 403

    # Alice submits recommendation acceptance + correction
    res_fb = client.post(
        "/api/feedback/recommendations",
        headers=hdr_a,
        json={"decision_id": dec.decision_id, "accepted": True, "notes": "Accurate"},
    )
    assert res_fb.status_code == 201

    res_corr = client.post(
        "/api/feedback/corrections",
        headers=hdr_a,
        json={
            "decision_id": dec.decision_id,
            "field_name": "price",
            "original_value": 100,
            "corrected_value": 110,
            "reason": "Updated list price",
            "verified": True,  # Analyst cannot self-verify ground truth
        },
    )
    assert res_corr.status_code == 201
    assert res_corr.get_json()["payload"]["verified"] is False

    res_ds = client.get("/api/feedback/dataset?only_with_feedback=true", headers=hdr_a)
    assert res_ds.status_code == 200
    body = res_ds.get_json()
    assert body["summary"]["total_decisions"] == 1
    assert len(body["dataset"]) == 1
    assert body["dataset"][0]["human_feedback"]["accepted"] is True
    assert len(body["dataset"][0]["corrections"]) == 1

    # Bob's dataset view is isolated (empty)
    res_ds_b = client.get("/api/feedback/dataset", headers=hdr_b)
    assert res_ds_b.status_code == 200
    assert res_ds_b.get_json()["dataset"] == []
