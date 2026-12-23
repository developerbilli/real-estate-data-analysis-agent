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
    # Seed distinct dataset versions (1..2 train, 3..4 eval) for genuinely disjoint evaluation
    for ver in (1, 2, 3, 4):
        for i in range(3):
            dec = svc.record_decision(
                decision_id=f"unsafe_v{ver}_{i}",
                dataset_version=ver,
                business_objective="missing_price_30pct",
                domain="data_cleaning",
                context={"context_key": "missing_price_30pct"},
                selected_action={"cleaning_strategy": "impute_unsafe"},
                available_actions=["impute_unsafe", "preserve_and_exclude"],
                propensity=0.5,
                tenant_id="company_a",
            )
            svc.record_verification_outcome(dec.decision_id, passed=False, data_quality_score=0.25, hard_constraint_violated=True)

        for i in range(3):
            dec = svc.record_decision(
                decision_id=f"safe_v{ver}_{i}",
                dataset_version=ver,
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
    assert len(ds.decisions) == 24
    assert ds.skipped_missing_propensity == 1
    assert ds.safety_violation_count == 12

    candidate = train_offline_policy(
        ds.decisions,
        domain="data_cleaning",
        version="cleaning_v2",
        default_action="impute_unsafe",
    )
    assert candidate.select_action("missing_price_30pct") == "preserve_and_exclude"
    assert "impute_unsafe" in candidate.excluded_unsafe_actions["missing_price_30pct"]


def test_offline_evaluation_ope_beats_unsafe_baseline(tmp_path: Path):
    from learning.offline_rl import split_decisions_grouped

    svc = _seed_feedback_store(tmp_path)
    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train_ds, eval_ds = split_decisions_grouped(ds.decisions, train_ratio=0.5)
    baseline = CandidatePolicy(
        version="baseline_v1",
        domain="data_cleaning",
        default_action="impute_unsafe",
    )
    candidate = train_offline_policy(
        train_ds,
        domain="data_cleaning",
        version="cleaning_v2",
        default_action="impute_unsafe",
    )

    rep = evaluate_policy_offline(
        candidate,
        baseline,
        eval_ds,
        reward_model_decisions=train_ds,
        reward_model_version="rm_empirical_v2",
    )
    assert rep.sample_count == 12
    assert rep.reward_model_is_out_of_sample is True
    assert rep.is_disjoint_evaluation is True
    assert rep.decision_id_overlap_count == 0
    assert rep.dataset_version_overlap == []
    assert rep.reward_model_version == "rm_empirical_v2"
    assert rep.policy_version_evaluated == "cleaning_v2"
    assert len(rep.evaluation_dataset_checksum) == 64
    assert len(rep.reward_model_dataset_checksum) == 64
    assert rep.passed_safety_gate is True
    assert rep.candidate_safety_violations == 0
    assert rep.baseline_safety_violations == 6
    assert rep.snips_improvement > 0.0
    assert rep.dm_improvement > 0.0
    assert rep.ci_lower_bound_passed is True
    assert rep.recommended_for_promotion is True
    assert rep.effective_sample_size > 0.0

    # Unsafe candidate must be blocked by safety gate
    unsafe_eval = evaluate_policy_offline(baseline, candidate, eval_ds, reward_model_decisions=train_ds)
    assert unsafe_eval.passed_safety_gate is False
    assert unsafe_eval.recommended_for_promotion is False


def test_policy_registry_approval_promotion_and_rollback(tmp_path: Path):
    from learning.offline_rl import split_decisions_grouped

    svc = _seed_feedback_store(tmp_path)
    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train_ds, eval_ds = split_decisions_grouped(ds.decisions, train_ratio=0.5)
    baseline = CandidatePolicy(version="baseline_v1", domain="data_cleaning", default_action="impute_unsafe")
    safe_v1 = CandidatePolicy(version="safe_v1", domain="data_cleaning", default_action="preserve_and_exclude")
    candidate_v2 = train_offline_policy(train_ds, "data_cleaning", "cleaning_v2", default_action="impute_unsafe")

    registry = PolicyRegistry(db_path=tmp_path / "policy_reg.db")

    # Unsafe policy cannot be approved
    bad_eval = evaluate_policy_offline(baseline, safe_v1, eval_ds, reward_model_decisions=train_ds)
    registry.register_candidate(baseline, bad_eval, evaluation_decisions=eval_ds)
    with pytest.raises(ValueError, match="safety gate"):
        registry.approve_policy("data_cleaning", "baseline_v1", approved_by="admin1", approver_role="admin")

    # Valid candidate beats baseline and passes safety + disjoint + CI gates
    good_eval = evaluate_policy_offline(
        candidate_v2,
        baseline,
        eval_ds,
        reward_model_decisions=train_ds,
        reward_model_version="rm_v2",
        bootstrap_seed=123,
    )
    registry.register_candidate(
        candidate_v2,
        good_eval,
        evaluation_decisions=eval_ds,
        training_decisions=train_ds,
    )

    # Preserved evaluation + training snapshots & full reproducibility bundle via get_version()
    entry_v2 = registry.get_version("data_cleaning", "cleaning_v2")
    assert entry_v2["reward_model_version"] == "rm_v2"
    assert entry_v2["evaluation_dataset_checksum"] == good_eval.evaluation_dataset_checksum
    assert len(entry_v2["evaluation_dataset"]) == len(eval_ds)
    assert entry_v2["training_dataset_checksum"] == good_eval.reward_model_dataset_checksum
    assert len(entry_v2["training_dataset"]) == len(train_ds)
    assert entry_v2["code_commit_sha"] != ""
    bundle = entry_v2["reproducibility_bundle"]
    assert bundle["bootstrap_seed"] == 123
    assert bundle["evaluation_params"]["bootstrap_seed"] == 123
    assert bundle["evaluation_params"]["min_ess"] == 3.0
    assert bundle["training_dataset_saved"] is True
    assert bundle["evaluation_dataset_saved"] is True
    assert bundle["candidate_policy"]["version"] == "cleaning_v2"
    assert bundle["evaluation_report"]["reward_model_version"] == "rm_v2"

    # Mismatched training_decisions checksum rejected at registration
    with pytest.raises(ValueError, match="training_decisions checksum does not match"):
        registry.register_candidate(
            CandidatePolicy(version="bad_train_snap", domain="data_cleaning", default_action="preserve_and_exclude"),
            good_eval,
            evaluation_decisions=eval_ds,
            training_decisions=eval_ds,
        )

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
    candidate_v3 = train_offline_policy(train_ds, "data_cleaning", "cleaning_v3", default_action="impute_unsafe")
    eval_v3 = evaluate_policy_offline(candidate_v3, baseline, eval_ds, reward_model_decisions=train_ds)
    registry.register_candidate(candidate_v3, eval_v3, evaluation_decisions=eval_ds)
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
    rep_low_ess = evaluate_policy_offline(cand, baseline, eval_g, reward_model_decisions=train_g, min_ess=999.0)
    assert rep_low_ess.min_ess_passed is False
    assert rep_low_ess.recommended_for_promotion is False
    assert any("ESS" in r for r in rep_low_ess.promotion_block_reasons)

    rep_bad_action = evaluate_policy_offline(cand, baseline, eval_g, reward_model_decisions=train_g, available_actions=["only_other"])
    assert rep_bad_action.recommended_for_promotion is False
    assert any("not in available_actions" in r or "invalid action" in r for r in rep_bad_action.promotion_block_reasons)


def test_conservative_promotion_blocks_insample_overlap_ci_and_tampering(tmp_path: Path):
    import json
    import sqlite3
    from learning.offline_rl import split_decisions_grouped

    svc = _seed_feedback_store(tmp_path)
    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train_ds, eval_ds = split_decisions_grouped(ds.decisions, train_ratio=0.5)
    baseline = CandidatePolicy(version="base", domain="data_cleaning", default_action="impute_unsafe")
    cand = train_offline_policy(train_ds, "data_cleaning", "cand_strict", default_action="impute_unsafe")
    reg = PolicyRegistry(db_path=tmp_path / "strict_reg.db")

    # 1. In-sample (reward_model_decisions omitted) MUST be blocked from promotion & approval
    rep_insample = evaluate_policy_offline(cand, baseline, eval_ds)
    assert rep_insample.reward_model_is_out_of_sample is False
    assert rep_insample.is_disjoint_evaluation is False
    assert rep_insample.recommended_for_promotion is False
    assert any("in-sample" in r for r in rep_insample.promotion_block_reasons)
    reg.register_candidate(cand, rep_insample, evaluation_decisions=eval_ds)
    with pytest.raises(ValueError, match="in-sample"):
        reg.approve_policy("data_cleaning", "cand_strict", approved_by="admin1", approver_role="admin")

    # 2. Overlapping decision_id MUST be blocked
    rep_id_overlap = evaluate_policy_offline(
        cand, baseline, eval_ds, reward_model_decisions=list(train_ds) + [eval_ds[0]]
    )
    assert rep_id_overlap.decision_id_overlap_count == 1
    assert rep_id_overlap.is_disjoint_evaluation is False
    assert rep_id_overlap.recommended_for_promotion is False
    cand_id = CandidatePolicy(version="cand_id_ov", domain="data_cleaning", default_action="preserve_and_exclude")
    reg.register_candidate(cand_id, rep_id_overlap, evaluation_decisions=eval_ds)
    with pytest.raises(ValueError, match="disjoint"):
        reg.approve_policy("data_cleaning", "cand_id_ov", approved_by="admin1", approver_role="admin")

    # 3. Overlapping dataset_version (even with distinct decision_ids) MUST be blocked
    same_ver_train = [d.model_copy(update={"dataset_version": eval_ds[0].dataset_version}) for d in train_ds]
    rep_ver_overlap = evaluate_policy_offline(cand, baseline, eval_ds, reward_model_decisions=same_ver_train)
    assert eval_ds[0].dataset_version in rep_ver_overlap.dataset_version_overlap
    assert rep_ver_overlap.is_disjoint_evaluation is False
    assert rep_ver_overlap.recommended_for_promotion is False
    cand_ver = CandidatePolicy(version="cand_ver_ov", domain="data_cleaning", default_action="preserve_and_exclude")
    reg.register_candidate(cand_ver, rep_ver_overlap, evaluation_decisions=eval_ds)
    with pytest.raises(ValueError, match="dataset_version overlap"):
        reg.approve_policy("data_cleaning", "cand_ver_ov", approved_by="admin1", approver_role="admin")

    # 4. Non-positive 95% CI lower bound blocks approval even if require_positive_ci_lower_bound=False at eval time
    equal_base = CandidatePolicy(version="eq_base", domain="data_cleaning", default_action="preserve_and_exclude")
    rep_no_ci = evaluate_policy_offline(
        cand, equal_base, eval_ds, reward_model_decisions=train_ds, require_positive_ci_lower_bound=False
    )
    cand_noci = CandidatePolicy(version="cand_noci", domain="data_cleaning", default_action="preserve_and_exclude")
    reg.register_candidate(cand_noci, rep_no_ci, evaluation_decisions=eval_ds)
    with pytest.raises(ValueError, match="95% CI lower bound"):
        reg.approve_policy("data_cleaning", "cand_noci", approved_by="admin1", approver_role="admin")

    # 5. Missing evaluation dataset snapshot blocks approval
    good_rep = evaluate_policy_offline(cand, baseline, eval_ds, reward_model_decisions=train_ds)
    cand_nosnap = CandidatePolicy(version="cand_nosnap", domain="data_cleaning", default_action="preserve_and_exclude")
    reg.register_candidate(cand_nosnap, good_rep)  # no evaluation_decisions saved
    with pytest.raises(ValueError, match="missing a preserved evaluation dataset"):
        reg.approve_policy("data_cleaning", "cand_nosnap", approved_by="admin1", approver_role="admin")

    # 6. Tampered evaluation_dataset_json fails SHA-256 integrity check at approval
    cand_tamper = CandidatePolicy(version="cand_tamper", domain="data_cleaning", default_action="preserve_and_exclude")
    reg.register_candidate(cand_tamper, good_rep, evaluation_decisions=eval_ds)
    with sqlite3.connect(tmp_path / "strict_reg.db") as conn:
        tampered = json.loads(
            conn.execute(
                "SELECT evaluation_dataset_json FROM policy_versions WHERE version = 'cand_tamper'"
            ).fetchone()[0]
        )
        tampered[0]["reward"] = 0.01
        conn.execute(
            "UPDATE policy_versions SET evaluation_dataset_json = ? WHERE version = 'cand_tamper'",
            (json.dumps(tampered),),
        )
        conn.commit()
    with pytest.raises(ValueError, match="checksum integrity check failed"):
        reg.approve_policy("data_cleaning", "cand_tamper", approved_by="admin1", approver_role="admin")

    # 7. Mismatched evaluation_decisions at registration raises ValueError immediately
    with pytest.raises(ValueError, match="checksum does not match"):
        reg.register_candidate(
            CandidatePolicy(version="cand_mismatch", domain="data_cleaning", default_action="preserve_and_exclude"),
            good_rep,
            evaluation_decisions=train_ds,
        )
