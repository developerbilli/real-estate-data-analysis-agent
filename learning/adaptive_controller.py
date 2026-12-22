"""Phase 18: Adaptive Real Estate Intelligence Controller (Policy Integration, Personalization, Drift & Rollback)."""

import math
from statistics import mean, stdev
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

from .feedback_service import FeedbackLearningService
from .offline_rl import GLOBAL_TENANT_ID, PolicyRegistry, build_historical_decision_dataset


class DriftReport(BaseModel):
    domain: str
    tenant_id: str = GLOBAL_TENANT_ID
    policy_scope: str = "global"  # tenant | global
    active_policy_version: Optional[str] = None
    sample_count: int = 0
    min_window_samples: int = 5
    baseline_mean_reward: float
    baseline_source: str = "explicit"
    recent_mean_reward: Optional[float] = None
    recent_std: Optional[float] = None
    recent_sem: Optional[float] = None
    recent_ci95_upper: Optional[float] = None
    reward_drop: float = 0.0
    recent_safety_violation_rate: float = 0.0
    confidence_confirmed: bool = False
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

        active, scope, eff_tenant = self.policy_registry.get_effective_policy(domain, tenant_id=tenant_id)
        if active is not None:
            action = active.select_action(context_key)
            if action in candidates:
                prob = active.action_probability(context_key, action)
                learned_choice: Dict[str, Any] = {
                    "domain": domain,
                    "tenant_id": tenant_id,
                    "policy_tenant_id": eff_tenant,
                    "policy_scope": scope,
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

    def _resolve_baseline(
        self,
        domain: str,
        active_version: Optional[str],
        explicit_baseline: Optional[float],
        tenant_id: Optional[str] = None,
    ) -> tuple:
        if explicit_baseline is not None:
            return float(explicit_baseline), "explicit"
        if active_version is not None:
            entry = self.policy_registry.get_version(domain, active_version, tenant_id=tenant_id)
            ev = entry["evaluation"] if entry else None
            if ev is not None:
                if ev.snips_candidate is not None and ev.sample_count > 0:
                    return float(ev.snips_candidate), f"policy_eval:{active_version}:snips"
                if ev.dm_candidate is not None and ev.sample_count > 0:
                    return float(ev.dm_candidate), f"policy_eval:{active_version}:dm"
        return 0.5, "fallback_default_0.5"

    def monitor_policy_drift(
        self,
        domain: str,
        baseline_mean_reward: Optional[float] = None,
        drop_threshold: float = 0.2,
        safety_threshold: float = 0.05,
        window_size: int = 20,
        min_window_samples: int = 5,
        tenant_id: Optional[str] = None,
    ) -> DriftReport:
        """Detect drift strictly within the requested tenant scope (or explicitly governed global scope)."""
        tkey = (tenant_id or "").strip() or GLOBAL_TENANT_ID
        policy_scope = "global" if tkey == GLOBAL_TENANT_ID else "tenant"
        active = self.policy_registry.get_active_policy(domain, tenant_id=tkey)
        active_version = active.version if active else None
        resolved_baseline, baseline_source = self._resolve_baseline(
            domain, active_version, baseline_mean_reward, tenant_id=tkey
        )

        # Strictly isolate tenant-specific drift monitoring from other tenants' outcomes
        ds_tenant_filter = None if tkey == GLOBAL_TENANT_ID else tkey
        ds = build_historical_decision_dataset(
            self.feedback_service.store, domain=domain, tenant_id=ds_tenant_filter
        )
        scoped = (
            [d for d in ds.decisions if d.policy_version == active_version]
            if active_version is not None
            else ds.decisions
        )
        recent = scoped[-window_size:] if window_size > 0 else scoped

        if not recent:
            return DriftReport(
                domain=domain,
                tenant_id=tkey,
                policy_scope=policy_scope,
                active_policy_version=active_version,
                sample_count=0,
                min_window_samples=min_window_samples,
                baseline_mean_reward=resolved_baseline,
                baseline_source=baseline_source,
                recent_mean_reward=None,
                reasons=["No logged decisions for active policy version in window yet."],
            )

        rewards = [d.reward for d in recent]
        recent_mean = round(mean(rewards), 4)
        recent_std = round(stdev(rewards), 4) if len(rewards) >= 2 else 0.0
        recent_sem = round(recent_std / math.sqrt(len(rewards)), 4) if len(rewards) >= 2 else 0.0
        ci95_upper = round(recent_mean + 1.96 * recent_sem, 4)
        reward_drop = round(resolved_baseline - recent_mean, 4)
        viol_count = sum(1 for d in recent if d.hard_constraint_violated)
        viol_rate = round(viol_count / len(recent), 4)

        if len(recent) < min_window_samples:
            return DriftReport(
                domain=domain,
                tenant_id=tkey,
                policy_scope=policy_scope,
                active_policy_version=active_version,
                sample_count=len(recent),
                min_window_samples=min_window_samples,
                baseline_mean_reward=resolved_baseline,
                baseline_source=baseline_source,
                recent_mean_reward=recent_mean,
                recent_std=recent_std,
                recent_sem=recent_sem,
                recent_ci95_upper=ci95_upper,
                reward_drop=reward_drop,
                recent_safety_violation_rate=viol_rate,
                confidence_confirmed=False,
                drift_detected=False,
                recommended_action="keep",
                reasons=[
                    f"Insufficient sample count ({len(recent)} < min_window_samples={min_window_samples}) to trigger drift action."
                ],
            )

        reasons: List[str] = []
        action = "keep"
        drift_detected = False
        confidence_confirmed = False

        if viol_rate >= safety_threshold and viol_count >= 2:
            drift_detected = True
            confidence_confirmed = True
            action = "rollback"
            reasons.append(
                f"Safety drift: violation rate {viol_rate:.2%} ({viol_count}/{len(recent)}) >= threshold {safety_threshold:.2%}."
            )
        elif viol_count == 1 and viol_rate >= safety_threshold:
            drift_detected = True
            action = "investigate"
            reasons.append(
                f"Single safety violation ({viol_count}/{len(recent)}); awaiting confirmation before automatic rollback."
            )

        if reward_drop >= drop_threshold:
            drift_detected = True
            # Confirm statistical significance using 95% upper confidence bound vs baseline
            if ci95_upper < resolved_baseline - drop_threshold:
                confidence_confirmed = True
                action = "rollback"
                reasons.append(
                    f"Confirmed reward drift: 95% CI upper ({ci95_upper}) < baseline - threshold ({round(resolved_baseline - drop_threshold, 4)})."
                )
            else:
                if action != "rollback":
                    action = "investigate"
                reasons.append(
                    f"Unconfirmed reward drop ({reward_drop}): 95% CI upper ({ci95_upper}) overlaps acceptable range."
                )

        if baseline_source == "fallback_default_0.5":
            reasons.append("Note: No policy-specific evaluation baseline found; using fallback 0.5.")

        return DriftReport(
            domain=domain,
            tenant_id=tkey,
            policy_scope=policy_scope,
            active_policy_version=active_version,
            sample_count=len(recent),
            min_window_samples=min_window_samples,
            baseline_mean_reward=resolved_baseline,
            baseline_source=baseline_source,
            recent_mean_reward=recent_mean,
            recent_std=recent_std,
            recent_sem=recent_sem,
            recent_ci95_upper=ci95_upper,
            reward_drop=reward_drop,
            recent_safety_violation_rate=viol_rate,
            confidence_confirmed=confidence_confirmed,
            drift_detected=drift_detected,
            recommended_action=action,
            reasons=reasons,
        )

    def promote_or_rollback_on_drift(
        self,
        domain: str,
        fallback_version: Optional[str] = None,
        actor: str = "drift_monitor",
        baseline_mean_reward: Optional[float] = None,
        drop_threshold: float = 0.2,
        safety_threshold: float = 0.05,
        window_size: int = 20,
        min_window_samples: int = 5,
        tenant_id: Optional[str] = None,
        approver_role: str = "admin",
        actor_tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Monitor drift within tenant/global scope and roll back safely when statistically confirmed."""
        tkey = (tenant_id or "").strip() or GLOBAL_TENANT_ID
        report = self.monitor_policy_drift(
            domain=domain,
            baseline_mean_reward=baseline_mean_reward,
            drop_threshold=drop_threshold,
            safety_threshold=safety_threshold,
            window_size=window_size,
            min_window_samples=min_window_samples,
            tenant_id=tkey,
        )
        rolled_back = False
        active_version = report.active_policy_version
        target = fallback_version or (
            self.policy_registry.get_previous_approved_version(domain, exclude_version=active_version, tenant_id=tkey)
            if active_version is not None
            else None
        )
        if report.recommended_action == "rollback" and report.confidence_confirmed and target and active_version != target:
            reason = "; ".join(report.reasons) or "Policy drift threshold exceeded"
            restored = self.policy_registry.rollback_policy(
                domain=domain,
                target_version=target,
                actor=actor,
                reason=reason,
                tenant_id=tkey,
                approver_role=approver_role,
                actor_tenant_id=actor_tenant_id,
            )
            rolled_back = True
            active_version = restored.version
        return {
            "drift_report": report.model_dump(),
            "rolled_back": rolled_back,
            "fallback_target": target,
            "active_policy_version": active_version,
            "tenant_id": tkey,
            "policy_scope": report.policy_scope,
        }
