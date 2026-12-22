"""Phase 18: Adaptive Real Estate Intelligence Controller (Policy Integration, Personalization, Drift & Rollback)."""

from statistics import mean
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .feedback_service import FeedbackLearningService
from .offline_rl import PolicyRegistry, build_historical_decision_dataset


class DriftReport(BaseModel):
    domain: str
    active_policy_version: Optional[str] = None
    sample_count: int = 0
    baseline_mean_reward: float
    recent_mean_reward: Optional[float] = None
    reward_drop: float = 0.0
    recent_safety_violation_rate: float = 0.0
    drift_detected: bool = False
    recommended_action: str = "keep"  # keep | investigate | rollback
    reasons: List[str] = Field(default_factory=list)


class AdaptivePolicyController:
    """Connects promoted offline RL policies and tenant-scoped bandits to the canonical workflow."""

    def __init__(
        self,
        feedback_service: FeedbackLearningService,
        policy_registry: PolicyRegistry,
    ) -> None:
        self.feedback_service = feedback_service
        self.policy_registry = policy_registry

    def choose_strategy(
        self,
        domain: str,
        context_key: str,
        candidates: List[str],
        tenant_id: str = "default",
        epsilon: float = 0.1,
    ) -> Dict[str, Any]:
        """Use the active approved offline RL policy if present; otherwise fall back to contextual bandit."""
        if not candidates:
            raise ValueError("candidates must be non-empty.")

        active = self.policy_registry.get_active_policy(domain)
        if active is not None:
            action = active.select_action(context_key)
            if action in candidates:
                prob = active.action_probability(context_key, action)
                return {
                    "domain": domain,
                    "tenant_id": tenant_id,
                    "context_key": context_key,
                    "selected_action": action,
                    "propensity": round(max(prob, 1e-6), 4),
                    "available_actions": list(candidates),
                    "policy_version": active.version,
                    "source": "active_policy",
                }

        bandit_choice = self.feedback_service.select_action(
            domain=domain,
            context_key=context_key,
            candidates=candidates,
            tenant_id=tenant_id,
            epsilon=epsilon,
        )
        bandit_choice["source"] = "bandit_fallback"
        return bandit_choice

    def personalize_recommendations(
        self,
        recommendations: List[Dict[str, Any]],
        business_objective: str,
        tenant_id: str = "default",
    ) -> List[Dict[str, Any]]:
        """Re-rank recommendations for tenant and objective without altering factual evidence fields."""
        if not recommendations:
            return []
        return self.feedback_service.rank_recommendations(
            recommendations=recommendations,
            business_objective=business_objective,
            tenant_id=tenant_id,
        )

    def monitor_policy_drift(
        self,
        domain: str,
        baseline_mean_reward: float = 0.5,
        drop_threshold: float = 0.2,
        safety_threshold: float = 0.05,
        window_size: int = 20,
    ) -> DriftReport:
        """Detect reward degradation and safety-violation spikes over the most recent decision window."""
        active = self.policy_registry.get_active_policy(domain)
        ds = build_historical_decision_dataset(self.feedback_service.store, domain=domain)
        recent = ds.decisions[-window_size:] if window_size > 0 else ds.decisions

        if not recent:
            return DriftReport(
                domain=domain,
                active_policy_version=active.version if active else None,
                sample_count=0,
                baseline_mean_reward=baseline_mean_reward,
                recent_mean_reward=None,
                reasons=["No logged decisions with propensities in window yet."],
            )

        recent_mean = round(mean(d.reward for d in recent), 4)
        reward_drop = round(baseline_mean_reward - recent_mean, 4)
        viol_count = sum(1 for d in recent if d.hard_constraint_violated)
        viol_rate = round(viol_count / len(recent), 4)

        reasons: List[str] = []
        action = "keep"
        drift_detected = False

        if viol_rate >= safety_threshold and viol_count > 0:
            drift_detected = True
            action = "rollback"
            reasons.append(
                f"Safety drift: violation rate {viol_rate:.2%} ({viol_count}/{len(recent)}) >= threshold {safety_threshold:.2%}."
            )

        if reward_drop >= drop_threshold:
            drift_detected = True
            if reward_drop >= drop_threshold * 1.5:
                action = "rollback"
            elif action != "rollback":
                action = "investigate"
            reasons.append(
                f"Reward drift: recent mean reward {recent_mean} dropped {reward_drop} below baseline {baseline_mean_reward}."
            )

        return DriftReport(
            domain=domain,
            active_policy_version=active.version if active else None,
            sample_count=len(recent),
            baseline_mean_reward=baseline_mean_reward,
            recent_mean_reward=recent_mean,
            reward_drop=reward_drop,
            recent_safety_violation_rate=viol_rate,
            drift_detected=drift_detected,
            recommended_action=action,
            reasons=reasons,
        )

    def promote_or_rollback_on_drift(
        self,
        domain: str,
        fallback_version: str,
        actor: str,
        baseline_mean_reward: float = 0.5,
        drop_threshold: float = 0.2,
        safety_threshold: float = 0.05,
        window_size: int = 20,
    ) -> Dict[str, Any]:
        """Monitor drift and automatically roll back to fallback_version when rollback is triggered."""
        report = self.monitor_policy_drift(
            domain=domain,
            baseline_mean_reward=baseline_mean_reward,
            drop_threshold=drop_threshold,
            safety_threshold=safety_threshold,
            window_size=window_size,
        )
        rolled_back = False
        active_version = report.active_policy_version
        if report.recommended_action == "rollback" and active_version != fallback_version:
            reason = "; ".join(report.reasons) or "Policy drift threshold exceeded"
            restored = self.policy_registry.rollback_policy(
                domain=domain,
                target_version=fallback_version,
                actor=actor,
                reason=reason,
            )
            rolled_back = True
            active_version = restored.version
        return {
            "drift_report": report.model_dump(),
            "rolled_back": rolled_back,
            "active_policy_version": active_version,
        }
