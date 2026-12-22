"""Phase 16: Feedback and Preference Learning Service coordinating records, corrections, verification, and bandits."""

import random
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from .decision_record import FeedbackEvent, LearningRecord, LearningRecordStore
from .policy_bandit import BoundedPolicyLearner, compute_composite_reward, scoped_context_key


class FeedbackLearningService:
    """High-level Phase 16 service capturing verified outcomes, preferences, and corrections safely."""

    def __init__(
        self,
        records_db_path: Optional[Path] = None,
        policy_db_path: Optional[Path] = None,
        policy_version: str = "bandit_policy_v1",
    ) -> None:
        self.store = LearningRecordStore(db_path=records_db_path)
        self.learner = BoundedPolicyLearner(db_path=policy_db_path)
        self.policy_version = policy_version

    def select_action(
        self,
        domain: str,
        context_key: str,
        candidates: List[str],
        tenant_id: str = "default",
        epsilon: float = 0.1,
        rng: Optional[random.Random] = None,
    ) -> Dict[str, Any]:
        """Select a bounded action using tenant-scoped contextual bandit with propensity tracking."""
        scoped = scoped_context_key(tenant_id, context_key)
        action, propensity = self.learner.select_action_with_propensity(
            domain=domain,
            context_key=scoped,
            candidates=candidates,
            epsilon=epsilon,
            rng=rng,
        )
        return {
            "domain": domain,
            "tenant_id": tenant_id,
            "context_key": context_key,
            "selected_action": action,
            "propensity": propensity,
            "available_actions": list(candidates),
            "policy_version": self.policy_version,
        }

    def record_decision(
        self,
        dataset_version: int,
        business_objective: str,
        domain: str,
        context: Dict[str, Any],
        selected_action: Dict[str, Any],
        available_actions: Optional[List[str]] = None,
        propensity: Optional[float] = None,
        tenant_id: str = "default",
        decision_id: Optional[str] = None,
        verification: Optional[Dict[str, Any]] = None,
        policy_version: Optional[str] = None,
        executed_action: Optional[Dict[str, Any]] = None,
        execution_mode: str = "active",
        shadow_recommended_action: Optional[Dict[str, Any]] = None,
        shadow_policy_version: Optional[str] = None,
        shadow_propensity: Optional[float] = None,
    ) -> LearningRecord:
        exec_act = executed_action or selected_action
        rec = LearningRecord(
            decision_id=decision_id or f"dec_{uuid.uuid4().hex[:12]}",
            dataset_version=dataset_version,
            business_objective=business_objective,
            tenant_id=tenant_id,
            domain=domain,
            available_actions=list(available_actions or []),
            propensity=propensity,
            context=context,
            selected_action=exec_act,
            executed_action=exec_act,
            execution_mode=execution_mode,
            shadow_recommended_action=shadow_recommended_action,
            shadow_policy_version=shadow_policy_version,
            shadow_propensity=shadow_propensity,
            verification=verification or {},
            policy_version=policy_version or self.policy_version,
        )
        self.store.save(rec)
        return rec

    def _extract_action_name(self, rec: LearningRecord) -> Optional[str]:
        for key in ("action", "strategy", "cleaning_strategy", "recommendation_type"):
            val = rec.selected_action.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        return None

    def _context_key_for_record(self, rec: LearningRecord) -> str:
        raw = str(rec.context.get("context_key") or rec.business_objective)
        return scoped_context_key(rec.tenant_id, raw)

    def _is_verification_failed(self, decision_id: str, rec: LearningRecord) -> bool:
        if rec.verification.get("passed") is False:
            return True
        for ev in self.store.get_feedback_events(decision_id):
            if ev.event_type == "verification_outcome" and ev.payload.get("passed") is False:
                return True
        return False

    def record_recommendation_feedback(
        self,
        decision_id: str,
        accepted: bool,
        submitted_by: str,
        tenant_id: str = "default",
        recommendation_id: Optional[str] = None,
        notes: str = "",
    ) -> FeedbackEvent:
        """Record accepted/rejected recommendation feedback. Enforces tenant isolation & safety gate."""
        rec = self.store.get(decision_id)
        if not rec:
            raise KeyError(f"LearningRecord '{decision_id}' not found.")
        if rec.tenant_id != tenant_id:
            raise PermissionError("Cannot submit feedback for another tenant's decision.")

        event_type = "recommendation_accepted" if accepted else "recommendation_rejected"
        ev = self.store.append_feedback(
            FeedbackEvent(
                decision_id=decision_id,
                event_type=event_type,
                tenant_id=tenant_id,
                submitted_by=submitted_by,
                payload={
                    "accepted": accepted,
                    "recommendation_id": recommendation_id,
                    "notes": notes,
                },
            )
        )

        # Hard safety gate: accepting a recommendation that failed verification must NOT give positive reward.
        action_name = self._extract_action_name(rec)
        if action_name:
            if accepted and self._is_verification_failed(decision_id, rec):
                self.learner.record_outcome(
                    domain=rec.domain,
                    context_key=self._context_key_for_record(rec),
                    action=action_name,
                    verified_reward=-1.0,
                    preference_reward=0.0,
                )
            else:
                pref_reward = 1.0 if accepted else -0.5
                self.learner.record_outcome(
                    domain=rec.domain,
                    context_key=self._context_key_for_record(rec),
                    action=action_name,
                    verified_reward=0.0,
                    preference_reward=pref_reward,
                )
        return ev

    def record_analyst_correction(
        self,
        decision_id: str,
        field_name: str,
        original_value: Any,
        corrected_value: Any,
        reason: str,
        submitted_by: str,
        tenant_id: str = "default",
        verified: bool = False,
    ) -> FeedbackEvent:
        """Capture an analyst correction; verified corrections penalize the faulty action."""
        rec = self.store.get(decision_id)
        if not rec:
            raise KeyError(f"LearningRecord '{decision_id}' not found.")
        if rec.tenant_id != tenant_id:
            raise PermissionError("Cannot submit correction for another tenant's decision.")

        ev = self.store.append_feedback(
            FeedbackEvent(
                decision_id=decision_id,
                event_type="analyst_correction",
                tenant_id=tenant_id,
                submitted_by=submitted_by,
                payload={
                    "field_name": field_name,
                    "original_value": original_value,
                    "corrected_value": corrected_value,
                    "reason": reason,
                    "verified": verified,
                },
            )
        )
        action_name = self._extract_action_name(rec)
        if action_name and verified:
            self.learner.record_outcome(
                domain=rec.domain,
                context_key=self._context_key_for_record(rec),
                action=action_name,
                verified_reward=-1.0,
                preference_reward=-0.25,
            )
        return ev

    def record_verification_outcome(
        self,
        decision_id: str,
        passed: bool,
        data_quality_score: float,
        failed_layers: Optional[List[str]] = None,
        hard_constraint_violated: bool = False,
    ) -> FeedbackEvent:
        """Record an independent verification outcome and update verified bandit reward."""
        rec = self.store.get(decision_id)
        if not rec:
            raise KeyError(f"LearningRecord '{decision_id}' not found.")
        score = max(0.0, min(1.0, float(data_quality_score)))
        ev = self.store.append_feedback(
            FeedbackEvent(
                decision_id=decision_id,
                event_type="verification_outcome",
                tenant_id=rec.tenant_id,
                submitted_by="independent_verifier",
                payload={
                    "passed": passed,
                    "data_quality_score": round(score, 4),
                    "failed_layers": list(failed_layers or []),
                    "hard_constraint_violated": hard_constraint_violated,
                },
            )
        )
        action_name = self._extract_action_name(rec)
        if action_name:
            v_reward = (
                compute_composite_reward(
                    analytical_correctness=1.0 if passed else 0.0,
                    data_quality_improvement=score,
                    business_alignment=0.5,
                    user_feedback=0.5,
                    operational_safety=0.0 if hard_constraint_violated else 1.0,
                    hard_constraint_violated=hard_constraint_violated or not passed,
                )
            )
            self.learner.record_outcome(
                domain=rec.domain,
                context_key=self._context_key_for_record(rec),
                action=action_name,
                verified_reward=v_reward,
                preference_reward=0.0,
            )
        return ev

    def record_business_outcome(
        self,
        decision_id: str,
        observed: bool,
        outcome_score: Optional[float] = None,
        notes: str = "",
        submitted_by: str = "system",
    ) -> FeedbackEvent:
        """Capture a delayed real-world business outcome for offline evaluation."""
        rec = self.store.get(decision_id)
        if not rec:
            raise KeyError(f"LearningRecord '{decision_id}' not found.")
        return self.store.append_feedback(
            FeedbackEvent(
                decision_id=decision_id,
                event_type="business_outcome",
                tenant_id=rec.tenant_id,
                submitted_by=submitted_by,
                payload={
                    "observed": observed,
                    "outcome_score": outcome_score,
                    "notes": notes,
                },
            )
        )

    def rank_recommendations(
        self,
        recommendations: List[Dict[str, Any]],
        business_objective: str,
        tenant_id: str = "default",
    ) -> List[Dict[str, Any]]:
        """Re-rank recommendation dicts using learned tenant-scoped preference + verified scores."""
        if not recommendations:
            return []
        keys = [str(r.get("recommendation_type") or r.get("supporting_insight_id") or f"rec_{i}") for i, r in enumerate(recommendations)]
        scoped = scoped_context_key(tenant_id, business_objective)
        stats = self.learner.get_action_scores("recommendation_ranking", scoped, keys)
        scored = [
            (stats[k]["score"], idx, rec)
            for idx, (k, rec) in enumerate(zip(keys, recommendations))
        ]
        scored.sort(key=lambda item: (item[0], -item[1]), reverse=True)
        return [item[2] for item in scored]

    def export_learning_dataset(
        self,
        domain: Optional[str] = None,
        tenant_id: Optional[str] = None,
        only_with_feedback: bool = False,
    ) -> List[Dict[str, Any]]:
        return self.store.build_learning_dataset(
            domain=domain,
            tenant_id=tenant_id,
            only_with_feedback=only_with_feedback,
        )

    def summary(self, tenant_id: Optional[str] = None) -> Dict[str, Any]:
        records = [r for r in self.store.list_all() if tenant_id is None or r.tenant_id == tenant_id]
        events = [e for e in self.store.get_feedback_events() if tenant_id is None or e.tenant_id == tenant_id]
        by_type: Dict[str, int] = {}
        for ev in events:
            by_type[ev.event_type] = by_type.get(ev.event_type, 0) + 1
        return {
            "total_decisions": len(records),
            "total_feedback_events": len(events),
            "events_by_type": by_type,
            "policy_version": self.policy_version,
        }

