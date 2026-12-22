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
        mode: str = "shadow",
    ) -> None:
        if mode not in ("shadow", "active"):
            raise ValueError(f"AdaptivePolicyController mode must be 'shadow' or 'active', got {mode!r}.")
        self.feedback_service = feedback_service
        self.policy_registry = policy_registry
        self.mode = mode

    def choose_strategy(
        self,
        domain: str,
        context_key: str,
        candidates: List[str],
        tenant_id: str = "default",
        epsilon: float = 0.1,
        baseline_action: str = "contract_validation_and_quarantine",
    ) -> Dict[str, Any]:
        """Select strategy. In 'shadow' mode, executes baseline while logging learned policy recommendation."""
        if not candidates:
            raise ValueError("candidates must be non-empty.")

        active = self.policy_registry.get_active_policy(domain)
        if active is not None:
            action = active.select_action(context_key)
            if action in candidates:
                prob = active.action_probability(context_key, action)
                learned_choice: Dict[str, Any] = {
                    "domain": domain,
                    "tenant_id": tenant_id,
                    "context_key": context_key,
                    "selected_action": action,
                    "propensity": round(max(prob, 1e-6), 4),
                    "available_actions": list(candidates),
                    "policy_version": active.version,
                    "source": "active_policy",
                }
            else:
                learned_choice = self.feedback_service.select_action(
                    domain=domain, context_key=context_key, candidates=candidates,
                    tenant_id=tenant_id, epsilon=epsilon,
                )
                learned_choice["source"] = "bandit_fallback"
        else:
            learned_choice = self.feedback_service.select_action(
                domain=domain,
                context_key=context_key,
                candidates=candidates,
                tenant_id=tenant_id,
                epsilon=epsilon,
            )
            learned_choice["source"] = "bandit_fallback"

        if self.mode == "shadow":
            safe_baseline = baseline_action if baseline_action in candidates else candidates[0]
            return {
                "domain": domain,
                "tenant_id": tenant_id,
                "context_key": context_key,
                "selected_action": safe_baseline,
                "propensity": 1.0,
                "available_actions": list(candidates),
                "policy_version": f"baseline_shadow_over_{learned_choice['policy_version']}",
                "source": "shadow_baseline",
                "mode": "shadow",
                "shadow_recommendation": learned_choice,
            }

        learned_choice["mode"] = "active"
        return learned_choice

    def personalize_recommendations(
        self,
        recommendations: List[Dict[str, Any]],
        business_objective: str,
        tenant_id: str = "default",
    ) -> List[Dict[str, Any]]:
        """In 'active' mode, re-rank recommendations; in 'shadow' mode, preserve deterministic order."""
        if not recommendations:
            return []
        if self.mode == "shadow":
            return list(recommendations)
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
        min_window_samples: int = 3,
    ) -> DriftReport:
        """Detect reward degradation and safety-violation spikes scoped strictly to the active policy version."""
        active = self.policy_registry.get_active_policy(domain)
        ds = build_historical_decision_dataset(self.feedback_service.store, domain=domain)
        scoped = (
            [d for d in ds.decisions if d.policy_version == active.version]
            if active is not None
            else ds.decisions
        )
        recent = scoped[-window_size:] if window_size > 0 else scoped

        if not recent:
            return DriftReport(
                domain=domain,
                active_policy_version=active.version if active else None,
                sample_count=0,
                baseline_mean_reward=baseline_mean_reward,
                recent_mean_reward=None,
                reasons=["No logged decisions for active policy version in window yet."],
            )

        recent_mean = round(mean(d.reward for d in recent), 4)
        reward_drop = round(baseline_mean_reward - recent_mean, 4)
        viol_count = sum(1 for d in recent if d.hard_constraint_violated)
        viol_rate = round(viol_count / len(recent), 4)

        if len(recent) < min_window_samples:
            return DriftReport(
                domain=domain,
                active_policy_version=active.version if active else None,
                sample_count=len(recent),
                baseline_mean_reward=baseline_mean_reward,
                recent_mean_reward=recent_mean,
                reward_drop=reward_drop,
                recent_safety_violation_rate=viol_rate,
                drift_detected=False,
                recommended_action="keep",
                reasons=[f"Insufficient sample count ({len(recent)} < min_window_samples={min_window_samples}) to trigger drift action."],
            )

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
        min_window_samples: int = 3,
    ) -> Dict[str, Any]:
        """Monitor drift and automatically roll back to fallback_version when rollback is triggered."""
        report = self.monitor_policy_drift(
            domain=domain,
            baseline_mean_reward=baseline_mean_reward,
            drop_threshold=drop_threshold,
            safety_threshold=safety_threshold,
            window_size=window_size,
            min_window_samples=min_window_samples,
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

