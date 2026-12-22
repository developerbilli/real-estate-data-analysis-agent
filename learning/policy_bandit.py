"""Bounded, explainable policy learner separating verified outcomes from human preferences."""

import math
import random
import sqlite3
import threading
from pathlib import Path
from typing import Dict, List, Optional, Tuple


class BoundedPolicyLearner:
    """Learns bounded action preferences (e.g., cleaning strategy) from verified + preference rewards."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or Path("data/learning_policy.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_db()

    def _init_db(self) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_stats (
                    domain TEXT NOT NULL,
                    context_key TEXT NOT NULL,
                    action TEXT NOT NULL,
                    pulls INTEGER NOT NULL DEFAULT 0,
                    verified_reward_sum REAL NOT NULL DEFAULT 0.0,
                    preference_reward_sum REAL NOT NULL DEFAULT 0.0,
                    PRIMARY KEY (domain, context_key, action)
                )
                """
            )
            conn.commit()

    def record_outcome(
        self,
        domain: str,
        context_key: str,
        action: str,
        verified_reward: float,
        preference_reward: float = 0.0,
    ) -> None:
        """Record a bounded decision outcome. Verified reward carries 2x weight over subjective preference."""
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO policy_stats (domain, context_key, action, pulls, verified_reward_sum, preference_reward_sum)
                VALUES (?, ?, ?, 1, ?, ?)
                ON CONFLICT(domain, context_key, action) DO UPDATE SET
                    pulls = pulls + 1,
                    verified_reward_sum = verified_reward_sum + excluded.verified_reward_sum,
                    preference_reward_sum = preference_reward_sum + excluded.preference_reward_sum
                """,
                (domain, context_key, action, verified_reward, preference_reward),
            )
            conn.commit()

    def select_best_action(self, domain: str, context_key: str, candidates: List[str]) -> str:
        """Select the highest-scoring candidate action, defaulting to the first candidate if unseen."""
        if not candidates:
            raise ValueError("candidates must be non-empty.")
        with self._lock, sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                """
                SELECT action, pulls, verified_reward_sum, preference_reward_sum
                FROM policy_stats
                WHERE domain = ? AND context_key = ?
                """,
                (domain, context_key),
            ).fetchall()
        scores: Dict[str, float] = {}
        for action, pulls, v_sum, p_sum in rows:
            if pulls > 0:
                scores[action] = (2.0 * v_sum + p_sum) / pulls
        best = max(candidates, key=lambda a: scores.get(a, 0.0))
        return best

    def select_action_with_propensity(
        self, domain: str, context_key: str, candidates: List[str], epsilon: float = 0.1
    ) -> Tuple[str, float]:
        """Epsilon-greedy contextual bandit selection returning (action, propensity)."""
        if not candidates:
            raise ValueError("candidates must be non-empty.")
        best = self.select_best_action(domain, context_key, candidates)
        n = len(candidates)
        if random.random() < epsilon:
            chosen = random.choice(candidates)
            propensity = (1.0 - epsilon) + (epsilon / n) if chosen == best else (epsilon / n)
            return chosen, round(propensity, 4)
        propensity = (1.0 - epsilon) + (epsilon / n)
        return best, round(propensity, 4)


def compute_composite_reward(
    analytical_correctness: float,
    data_quality_improvement: float,
    business_alignment: float,
    user_feedback: float,
    operational_safety: float,
    hard_constraint_violated: bool = False,
) -> float:
    """Compute R = 0.30A + 0.20D + 0.20B + 0.15U + 0.15S, blocking any hard-constraint violation."""
    for name, val in (
        ("analytical_correctness", analytical_correctness),
        ("data_quality_improvement", data_quality_improvement),
        ("business_alignment", business_alignment),
        ("user_feedback", user_feedback),
        ("operational_safety", operational_safety),
    ):
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise ValueError(f"{name} must be finite and in [0.0, 1.0], got {val}.")
    if hard_constraint_violated:
        return -1.0
    return round(
        0.30 * analytical_correctness
        + 0.20 * data_quality_improvement
        + 0.20 * business_alignment
        + 0.15 * user_feedback
        + 0.15 * operational_safety,
        4,
    )

