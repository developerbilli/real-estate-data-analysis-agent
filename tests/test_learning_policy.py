"""Tests for bounded RL policy learner."""

from pathlib import Path
from learning.decision_record import LearningRecord, LearningRecordStore
from learning.policy_bandit import BoundedPolicyLearner, compute_composite_reward


def test_bounded_policy_learner_prefers_verified_safe_cleaning(tmp_path: Path):
    db_path = tmp_path / "policy.db"
    learner = BoundedPolicyLearner(db_path=db_path)
    candidates = ["drop_incomplete", "impute_cohort", "preserve_and_exclude"]

    # Imputing across mixed cohorts caused statistical distortion (negative verified reward)
    learner.record_outcome("data_cleaning", "missing_price_30pct", "impute_cohort", verified_reward=-1.0, preference_reward=0.5)
    # Preserving and excluding from price mean passed verification cleanly
    learner.record_outcome("data_cleaning", "missing_price_30pct", "preserve_and_exclude", verified_reward=1.0, preference_reward=0.5)

    best = learner.select_best_action("data_cleaning", "missing_price_30pct", candidates)
    assert best == "preserve_and_exclude"

    # Reload from disk to verify persistence
    learner2 = BoundedPolicyLearner(db_path=db_path)
    assert learner2.select_best_action("data_cleaning", "missing_price_30pct", candidates) == "preserve_and_exclude"


def test_learning_record_store_and_composite_reward(tmp_path: Path):
    assert compute_composite_reward(1.0, 1.0, 1.0, 1.0, 1.0, hard_constraint_violated=True) == -1.0
    assert compute_composite_reward(1.0, 1.0, 1.0, 1.0, 1.0) == 1.0

    store = LearningRecordStore(db_path=tmp_path / "records.db")
    rec = LearningRecord(
        decision_id="decision_001",
        dataset_version=3,
        business_objective="inventory_risk_analysis",
        context={"missing_price_percentage": 12.5, "duplicate_percentage": 2.0, "property_type": "residential"},
        selected_action={"cleaning_strategy": "cohort_based_imputation"},
        verification={"passed": True, "data_quality_score": 0.94},
        human_feedback={"accepted": True, "correction_required": False},
        business_outcome={"observed": False},
        policy_version="cleaning_policy_v1",
    )
    store.save(rec)
    loaded = store.list_all()
    assert len(loaded) == 1
    assert loaded[0].decision_id == "decision_001"
    assert loaded[0].policy_version == "cleaning_policy_v1"



def test_reward_validation_propensity_and_append_only(tmp_path: Path):
    import sqlite3
    import pytest

    with pytest.raises(ValueError):
        compute_composite_reward(1.5, 1.0, 1.0, 1.0, 1.0)
    with pytest.raises(ValueError):
        compute_composite_reward(float("nan"), 1.0, 1.0, 1.0, 1.0)

    learner = BoundedPolicyLearner(db_path=tmp_path / "prop.db")
    action, prop = learner.select_action_with_propensity("data_cleaning", "ctx", ["a", "b"], epsilon=0.2)
    assert action in ("a", "b")
    assert 0.0 < prop <= 1.0

    store = LearningRecordStore(db_path=tmp_path / "append.db")
    rec = LearningRecord(decision_id="d_imm", dataset_version=1, business_objective="obj")
    store.save(rec)
    with pytest.raises(sqlite3.IntegrityError):
        store.save(rec)
