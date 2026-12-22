"""Tests for bounded RL policy learner."""

from pathlib import Path
from learning.policy_bandit import BoundedPolicyLearner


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

