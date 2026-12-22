"""Tests for Phase 17: Offline RL Dataset, OPE (IPS/SNIPS/DM), Safety Gate, Approval, Promotion & Rollback."""

from pathlib import Path

import pytest

from learning.feedback_service import FeedbackLearningService
from learning.offline_rl import (
    CandidatePolicy,
    PolicyRegistry,
    build_historical_decision_dataset,
    evaluate_policy_offline,
    train_offline_policy,
)


def _seed_feedback_store(tmp_path: Path) -> FeedbackLearningService:
    svc = FeedbackLearningService(
        records_db_path=tmp_path / "lr.db",
        policy_db_path=tmp_path / "lp.db",
    )
    # 6 decisions where 'impute_unsafe' fails verification / violates safety gate
    for i in range(6):
        dec = svc.record_decision(
            decision_id=f"unsafe_{i}",
            dataset_version=1,
            business_objective="missing_price_30pct",
            domain="data_cleaning",
            context={"context_key": "missing_price_30pct"},
            selected_action={"cleaning_strategy": "impute_unsafe"},
            available_actions=["impute_unsafe", "preserve_and_exclude"],
            propensity=0.5,
            tenant_id="company_a",
        )
        svc.record_verification_outcome(dec.decision_id, passed=False, data_quality_score=0.25, hard_constraint_violated=True)

    # 6 decisions where 'preserve_and_exclude' passes verification & gets positive outcome
    for i in range(6):
        dec = svc.record_decision(
            decision_id=f"safe_{i}",
            dataset_version=1,
            business_objective="missing_price_30pct",
            domain="data_cleaning",
            context={"context_key": "missing_price_30pct"},
            selected_action={"cleaning_strategy": "preserve_and_exclude"},
            available_actions=["impute_unsafe", "preserve_and_exclude"],
            propensity=0.5,
            tenant_id="company_a",
        )
        svc.record_verification_outcome(dec.decision_id, passed=True, data_quality_score=0.95)
        svc.record_recommendation_feedback(dec.decision_id, accepted=True, submitted_by="alice", tenant_id="company_a")
        svc.record_business_outcome(dec.decision_id, observed=True, outcome_score=0.9)

    # 1 decision without propensity — must be skipped transparently
    svc.record_decision(
        decision_id="no_prop_1",
        dataset_version=1,
        business_objective="missing_price_30pct",
        domain="data_cleaning",
        context={"context_key": "missing_price_30pct"},
        selected_action={"cleaning_strategy": "preserve_and_exclude"},
        available_actions=["impute_unsafe", "preserve_and_exclude"],
        propensity=None,
        tenant_id="company_a",
    )
    return svc


def test_build_historical_dataset_and_train_safe_offline_policy(tmp_path: Path):
    svc = _seed_feedback_store(tmp_path)
    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    assert len(ds.decisions) == 12
    assert ds.skipped_missing_propensity == 1
    assert ds.safety_violation_count == 6

    candidate = train_offline_policy(
        ds.decisions,
        domain="data_cleaning",
        version="cleaning_v2",
        default_action="impute_unsafe",
    )
    assert candidate.select_action("missing_price_30pct") == "preserve_and_exclude"
    assert "impute_unsafe" in candidate.excluded_unsafe_actions["missing_price_30pct"]


def test_offline_evaluation_ope_beats_unsafe_baseline(tmp_path: Path):
    svc = _seed_feedback_store(tmp_path)
    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    baseline = CandidatePolicy(
        version="baseline_v1",
        domain="data_cleaning",
        default_action="impute_unsafe",
    )
    candidate = train_offline_policy(
        ds.decisions,
        domain="data_cleaning",
        version="cleaning_v2",
        default_action="impute_unsafe",
    )

    rep = evaluate_policy_offline(candidate, baseline, ds.decisions)
    assert rep.sample_count == 12
    assert rep.passed_safety_gate is True
    assert rep.candidate_safety_violations == 0
    assert rep.baseline_safety_violations == 6
    assert rep.snips_improvement > 0.0
    assert rep.dm_improvement > 0.0
    assert rep.recommended_for_promotion is True
    assert rep.effective_sample_size > 0.0

    # Unsafe candidate must be blocked by safety gate
    unsafe_eval = evaluate_policy_offline(baseline, candidate, ds.decisions)
    assert unsafe_eval.passed_safety_gate is False
    assert unsafe_eval.recommended_for_promotion is False


def test_policy_registry_approval_promotion_and_rollback(tmp_path: Path):
    svc = _seed_feedback_store(tmp_path)
    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    baseline = CandidatePolicy(version="baseline_v1", domain="data_cleaning", default_action="impute_unsafe")
    safe_v1 = CandidatePolicy(version="safe_v1", domain="data_cleaning", default_action="preserve_and_exclude")
    candidate_v2 = train_offline_policy(ds.decisions, "data_cleaning", "cleaning_v2", default_action="impute_unsafe")

    registry = PolicyRegistry(db_path=tmp_path / "policy_reg.db")

    # Unsafe policy cannot be approved
    bad_eval = evaluate_policy_offline(baseline, safe_v1, ds.decisions)
    registry.register_candidate(baseline, bad_eval)
    with pytest.raises(ValueError, match="safety gate"):
        registry.approve_policy("data_cleaning", "baseline_v1", approved_by="admin1", approver_role="admin")

    # Valid candidate beats baseline and passes safety gate
    good_eval = evaluate_policy_offline(candidate_v2, baseline, ds.decisions)
    registry.register_candidate(candidate_v2, good_eval)

    # Analyst cannot approve policy
    with pytest.raises(PermissionError):
        registry.approve_policy("data_cleaning", "cleaning_v2", approved_by="alice", approver_role="analyst")

    # Cannot activate before approval
    with pytest.raises(ValueError, match="approved"):
        registry.activate_policy("data_cleaning", "cleaning_v2", actor="admin1")

    # Admin approves and activates v2
    registry.approve_policy("data_cleaning", "cleaning_v2", approved_by="admin1", approver_role="admin")
    active = registry.activate_policy("data_cleaning", "cleaning_v2", actor="admin1")
    assert active.version == "cleaning_v2"
    assert registry.get_active_policy("data_cleaning").version == "cleaning_v2"

    # Register & promote v3, then roll back to v2
    candidate_v3 = train_offline_policy(ds.decisions, "data_cleaning", "cleaning_v3", default_action="impute_unsafe")
    eval_v3 = evaluate_policy_offline(candidate_v3, baseline, ds.decisions)
    registry.register_candidate(candidate_v3, eval_v3)
    registry.approve_policy("data_cleaning", "cleaning_v3", approved_by="admin1", approver_role="admin")
    registry.activate_policy("data_cleaning", "cleaning_v3", actor="admin1")
    assert registry.get_active_policy("data_cleaning").version == "cleaning_v3"

    rolled = registry.rollback_policy("data_cleaning", "cleaning_v2", actor="admin1", reason="Drift check")
    assert rolled.version == "cleaning_v2"
    assert registry.get_active_policy("data_cleaning").version == "cleaning_v2"

    audit = registry.get_audit_log("data_cleaning")
    assert any(a["action"] == "rollback" and a["version"] == "cleaning_v2" for a in audit)



def test_candidate_policy_validation_and_holdout_bootstrap_ci(tmp_path: Path):
    from learning.offline_rl import evaluate_policy_with_holdout, split_decisions_grouped

    # Invalid probability distribution must be rejected
    with pytest.raises(ValueError, match="sums to"):
        CandidatePolicy(
            version="bad_sum",
            domain="data_cleaning",
            default_action="a",
            policy_map={"ctx": {"a": 0.4, "b": 0.4}},
        )

    with pytest.raises(ValueError, match="Invalid probability"):
        CandidatePolicy(
            version="bad_prob",
            domain="data_cleaning",
            default_action="a",
            policy_map={"ctx": {"a": -0.1, "b": 1.1}},
        )

    # Seed grouped dataset across dataset versions 1..4
    svc = FeedbackLearningService(
        records_db_path=tmp_path / "h_lr.db",
        policy_db_path=tmp_path / "h_lp.db",
    )
    for ver in (1, 2, 3, 4):
        for i in range(4):
            d_bad = svc.record_decision(
                decision_id=f"v{ver}_bad_{i}", dataset_version=ver,
                business_objective="missing_price", domain="data_cleaning",
                context={"context_key": "missing_price"},
                selected_action={"cleaning_strategy": "impute_unsafe"},
                available_actions=["impute_unsafe", "preserve_and_exclude"],
                propensity=0.5,
            )
            svc.record_verification_outcome(d_bad.decision_id, passed=False, data_quality_score=0.2, hard_constraint_violated=True)

            d_ok = svc.record_decision(
                decision_id=f"v{ver}_ok_{i}", dataset_version=ver,
                business_objective="missing_price", domain="data_cleaning",
                context={"context_key": "missing_price"},
                selected_action={"cleaning_strategy": "preserve_and_exclude"},
                available_actions=["impute_unsafe", "preserve_and_exclude"],
                propensity=0.5,
            )
            svc.record_verification_outcome(d_ok.decision_id, passed=True, data_quality_score=0.95)
            svc.record_business_outcome(d_ok.decision_id, observed=True, outcome_score=0.9)

    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train_g, eval_g = split_decisions_grouped(ds.decisions, train_ratio=0.5)
    assert {d.dataset_version for d in train_g}.isdisjoint({d.dataset_version for d in eval_g})

    baseline = CandidatePolicy(version="base", domain="data_cleaning", default_action="impute_unsafe")
    cand, rep = evaluate_policy_with_holdout(
        decisions=ds.decisions,
        domain="data_cleaning",
        version="holdout_v2",
        baseline=baseline,
        split_mode="grouped",
        train_ratio=0.5,
        min_ess=5.0,
        min_sample_count=10,
        require_positive_ci_lower_bound=True,
    )
    assert cand.select_action("missing_price") == "preserve_and_exclude"
    assert rep.reward_model_is_out_of_sample is True
    assert rep.min_sample_count_passed is True
    assert rep.min_ess_passed is True
    assert rep.ci_lower_bound_passed is True
    assert rep.snips_improvement_ci95_low is not None and rep.snips_improvement_ci95_low > 0.0
    assert rep.recommended_for_promotion is True

    # Low ESS or invalid action universe MUST block promotion
    rep_low_ess = evaluate_policy_offline(cand, baseline, eval_g, min_ess=999.0)
    assert rep_low_ess.min_ess_passed is False
    assert rep_low_ess.recommended_for_promotion is False
    assert any("ESS" in r for r in rep_low_ess.promotion_block_reasons)

    rep_bad_action = evaluate_policy_offline(cand, baseline, eval_g, available_actions=["only_other"])
    assert rep_bad_action.recommended_for_promotion is False
    assert any("not in available_actions" in r or "invalid action" in r for r in rep_bad_action.promotion_block_reasons)
