"""Phase 17: Offline RL Dataset, Action/Reward Models, OPE (IPS/SNIPS/DM) & Versioned Policy Registry."""

import hashlib
import json
import math
import os
import random
import sqlite3
import subprocess
import threading
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pydantic import BaseModel, Field, model_validator

from .decision_record import LearningRecordStore
from .policy_bandit import compute_composite_reward


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class HistoricalDecision(BaseModel):
    decision_id: str
    dataset_version: int
    tenant_id: str
    domain: str
    context_key: str
    available_actions: List[str] = Field(default_factory=list)
    logged_action: str
    logged_propensity: float
    reward: float
    reward_components: Dict[str, float] = Field(default_factory=dict)
    verification_passed: bool = False
    hard_constraint_violated: bool = False
    policy_version: str = "policy_v1"


class HistoricalDatasetResult(BaseModel):
    domain: Optional[str] = None
    decisions: List[HistoricalDecision] = Field(default_factory=list)
    skipped_missing_propensity: int = 0
    skipped_missing_action: int = 0
    safety_violation_count: int = 0


class CandidatePolicy(BaseModel):
    version: str
    domain: str
    default_action: str
    # context_key -> {action: probability}
    policy_map: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    excluded_unsafe_actions: Dict[str, List[str]] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now_iso)

    def action_probability(self, context_key: str, action: str) -> float:
        dist = self.policy_map.get(context_key)
        if dist:
            return float(dist.get(action, 0.0))
        return 1.0 if action == self.default_action else 0.0

    def select_action(self, context_key: str) -> str:
        dist = self.policy_map.get(context_key)
        if dist:
            return max(dist.items(), key=lambda item: item[1])[0]
        return self.default_action

    @model_validator(mode="after")
    def _validate_probability_distributions(self) -> "CandidatePolicy":
        for ctx, dist in self.policy_map.items():
            if not dist:
                raise ValueError(f"Empty action distribution for context '{ctx}'.")
            total = 0.0
            for act, prob in dist.items():
                if not math.isfinite(prob) or not (0.0 <= prob <= 1.0):
                    raise ValueError(f"Invalid probability {prob} for ({ctx}, {act}); must be finite in [0, 1].")
                total += prob
            if abs(total - 1.0) > 1e-3:
                raise ValueError(f"Action distribution for context '{ctx}' sums to {total:.4f}, expected 1.0.")
        return self

    def validate_against_actions(self, available_actions: Sequence[str]) -> List[str]:
        """Validate default_action and every positive-probability action against the allowed action set."""
        allowed = set(available_actions)
        issues: List[str] = []
        if allowed and self.default_action not in allowed:
            issues.append(f"default_action '{self.default_action}' is not in available_actions {sorted(allowed)}.")
        for ctx, dist in self.policy_map.items():
            for act, prob in dist.items():
                if prob > 0.0 and allowed and act not in allowed:
                    issues.append(f"Context '{ctx}' assigns prob {prob} to invalid action '{act}'.")
        return issues


class OfflineEvaluationReport(BaseModel):
    domain: str
    candidate_version: str
    baseline_version: str
    sample_count: int
    ips_candidate: float
    ips_baseline: float
    snips_candidate: float
    snips_baseline: float
    dm_candidate: float
    dm_baseline: float
    effective_sample_size: float
    snips_improvement: float
    dm_improvement: float
    snips_improvement_ci95_low: Optional[float] = None
    snips_improvement_ci95_high: Optional[float] = None
    dm_improvement_ci95_low: Optional[float] = None
    dm_improvement_ci95_high: Optional[float] = None
    reward_model_version: str = "empirical_mean_v1"
    reward_model_is_out_of_sample: bool = False
    is_disjoint_evaluation: bool = False
    decision_id_overlap_count: int = 0
    dataset_version_overlap: List[int] = Field(default_factory=list)
    evaluation_decision_ids: List[str] = Field(default_factory=list)
    evaluation_dataset_checksum: str = ""
    reward_model_dataset_checksum: str = ""
    policy_version_evaluated: str = ""
    evaluation_params: Dict[str, Any] = Field(default_factory=dict)
    bootstrap_seed: int = 42
    code_commit_sha: str = ""
    candidate_safety_violations: int
    baseline_safety_violations: int
    candidate_safety_violation_rate: float = 0.0
    min_sample_count_passed: bool = True
    min_ess_passed: bool = True
    safety_threshold_passed: bool = True
    ci_lower_bound_passed: bool = True
    passed_safety_gate: bool
    recommended_for_promotion: bool
    promotion_block_reasons: List[str] = Field(default_factory=list)
    warnings: List[str] = Field(default_factory=list)


def _extract_action(selected_action: Dict[str, Any]) -> Optional[str]:
    for key in ("action", "strategy", "cleaning_strategy", "recommendation_type"):
        val = selected_action.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return None


def _clamp01(value: Any, default: float = 0.5) -> float:
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(f):
        return default
    return max(0.0, min(1.0, f))


def build_historical_decision_dataset(
    store: LearningRecordStore,
    domain: Optional[str] = None,
    tenant_id: Optional[str] = None,
) -> HistoricalDatasetResult:
    """Convert append-only LearningRecordStore data into typed offline RL transitions."""
    raw_rows = store.build_learning_dataset(domain=domain, tenant_id=tenant_id, only_with_feedback=False)
    decisions: List[HistoricalDecision] = []
    skipped_prop = 0
    skipped_action = 0
    violations = 0

    for row in raw_rows:
        # Always use the truly executed action — never credit baseline outcome to a shadow recommendation.
        action = _extract_action(row.get("executed_action") or row.get("selected_action") or {})
        if not action:
            skipped_action += 1
            continue

        prop = row.get("propensity")
        if prop is None or not isinstance(prop, (int, float)) or not math.isfinite(prop) or not (0.0 < prop <= 1.0):
            skipped_prop += 1
            continue

        ver = row.get("verification") or {}
        hf = row.get("human_feedback") or {}
        bo = row.get("business_outcome") or {}

        ver_passed = bool(ver.get("passed", False))
        hard_viol = bool(ver.get("hard_constraint_violated", False)) or (ver.get("passed") is False)
        if hard_viol:
            violations += 1

        # Reward model components normalized to [0.0, 1.0]
        a_score = 1.0 if ver_passed else 0.0
        d_score = _clamp01(ver.get("data_quality_score"), default=0.5 if ver_passed else 0.0)
        b_score = _clamp01(bo.get("outcome_score"), default=0.5) if bo.get("observed") else 0.5
        if hf.get("accepted") is True:
            u_score = 1.0
        elif hf.get("accepted") is False:
            u_score = 0.0
        else:
            u_score = 0.5
        if hf.get("correction_required") and any(c.get("verified") for c in (row.get("corrections") or [])):
            a_score = 0.0
            hard_viol = True
            violations += 1 if not bool(ver.get("hard_constraint_violated", False)) and ver.get("passed") is not False else 0
        s_score = 0.0 if hard_viol else 1.0

        reward = compute_composite_reward(
            analytical_correctness=a_score,
            data_quality_improvement=d_score,
            business_alignment=b_score,
            user_feedback=u_score,
            operational_safety=s_score,
            hard_constraint_violated=hard_viol,
        )

        ctx = row.get("context") or {}
        ctx_key = str(ctx.get("context_key") or row.get("business_objective") or "default")
        decisions.append(HistoricalDecision(
            decision_id=row["decision_id"],
            dataset_version=int(row["dataset_version"]),
            tenant_id=row["tenant_id"],
            domain=row["domain"],
            context_key=ctx_key,
            available_actions=list(row.get("available_actions") or [action]),
            logged_action=action,
            logged_propensity=float(prop),
            reward=reward,
            reward_components={"A": a_score, "D": d_score, "B": b_score, "U": u_score, "S": s_score},
            verification_passed=ver_passed,
            hard_constraint_violated=hard_viol,
            policy_version=row.get("policy_version", "policy_v1"),
        ))

    return HistoricalDatasetResult(
        domain=domain,
        decisions=decisions,
        skipped_missing_propensity=skipped_prop,
        skipped_missing_action=skipped_action,
        safety_violation_count=violations,
    )


def summarize_shadow_vs_executed(
    store: LearningRecordStore,
    domain: Optional[str] = None,
    tenant_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Report action coverage and shadow-vs-executed divergence without assigning baseline outcomes to shadow actions."""
    rows = store.build_learning_dataset(domain=domain, tenant_id=tenant_id, only_with_feedback=False)
    exec_counts: Dict[str, int] = {}
    shadow_counts: Dict[str, int] = {}
    shadow_total = 0
    agreements = 0

    for row in rows:
        ea = _extract_action(row.get("executed_action") or row.get("selected_action") or {})
        if ea:
            exec_counts[ea] = exec_counts.get(ea, 0) + 1
        if row.get("execution_mode") == "shadow" and row.get("shadow_recommended_action"):
            shadow_total += 1
            sa = _extract_action(row["shadow_recommended_action"])
            if sa:
                shadow_counts[sa] = shadow_counts.get(sa, 0) + 1
                if sa == ea:
                    agreements += 1

    unobserved = sorted(a for a in shadow_counts.keys() if exec_counts.get(a, 0) == 0)
    warnings: List[str] = []
    if unobserved:
        warnings.append(
            f"Shadow-recommended action(s) {unobserved} have ZERO executed outcome records; "
            "offline counterfactual outcomes cannot be estimated from baseline runs alone."
        )
    return {
        "total_decisions": len(rows),
        "shadow_decisions": shadow_total,
        "agreement_count": agreements,
        "agreement_rate": round(agreements / shadow_total, 4) if shadow_total > 0 else None,
        "executed_action_counts": exec_counts,
        "shadow_action_counts": shadow_counts,
        "unobserved_shadow_actions": unobserved,
        "warnings": warnings,
    }


def train_offline_policy(
    decisions: Sequence[HistoricalDecision],
    domain: str,
    version: str,
    default_action: str,
    min_samples: int = 1,
    exploration_smoothing: float = 0.0,
) -> CandidatePolicy:
    """Train a conservative contextual policy offline, strictly excluding actions with safety violations."""
    if not (0.0 <= exploration_smoothing < 1.0):
        raise ValueError("exploration_smoothing must be in [0.0, 1.0).")

    grouped: Dict[str, Dict[str, List[float]]] = {}
    unsafe_by_ctx: Dict[str, set] = {}
    actions_by_ctx: Dict[str, set] = {}

    for d in decisions:
        if d.domain != domain:
            continue
        actions_by_ctx.setdefault(d.context_key, set()).update(d.available_actions or [d.logged_action])
        if d.hard_constraint_violated:
            unsafe_by_ctx.setdefault(d.context_key, set()).add(d.logged_action)
        grouped.setdefault(d.context_key, {}).setdefault(d.logged_action, []).append(d.reward)

    policy_map: Dict[str, Dict[str, float]] = {}
    excluded_map: Dict[str, List[str]] = {}

    for ctx_key, action_rewards in grouped.items():
        unsafe = unsafe_by_ctx.get(ctx_key, set())
        if unsafe:
            excluded_map[ctx_key] = sorted(unsafe)

        safe_scores: Dict[str, float] = {}
        for act, rlist in action_rewards.items():
            if act in unsafe or len(rlist) < min_samples:
                continue
            safe_scores[act] = mean(rlist)

        if not safe_scores:
            # Fall back to default_action unless default itself is marked unsafe in this context
            if default_action not in unsafe:
                policy_map[ctx_key] = {default_action: 1.0}
            continue

        best_action = max(safe_scores.items(), key=lambda item: item[1])[0]
        safe_candidates = sorted(safe_scores.keys())
        if exploration_smoothing > 0.0 and len(safe_candidates) > 1:
            eps = exploration_smoothing
            dist = {
                a: round((1.0 - eps) + eps / len(safe_candidates), 6) if a == best_action else round(eps / len(safe_candidates), 6)
                for a in safe_candidates
            }
            policy_map[ctx_key] = dist
        else:
            policy_map[ctx_key] = {best_action: 1.0}

    return CandidatePolicy(
        version=version,
        domain=domain,
        default_action=default_action,
        policy_map=policy_map,
        excluded_unsafe_actions=excluded_map,
    )


def _evaluate_policy_ope(
    policy: CandidatePolicy,
    decisions: Sequence[HistoricalDecision],
    reward_model: Dict[Tuple[str, str], float],
    global_mean_reward: float,
    max_weight: float,
) -> Tuple[float, float, float, float, int]:
    """Return (ips, snips, dm, ess, safety_violations)."""
    if not decisions:
        return 0.0, 0.0, 0.0, 0.0, 0

    weights: List[float] = []
    weighted_rewards: List[float] = []
    dm_vals: List[float] = []
    safety_violations = 0

    for d in decisions:
        pi_prob = policy.action_probability(d.context_key, d.logged_action)
        w = min(max_weight, pi_prob / d.logged_propensity)
        weights.append(w)
        weighted_rewards.append(w * d.reward)
        if d.hard_constraint_violated and pi_prob > 0.0:
            safety_violations += 1

        # Direct Method expectation over the policy distribution
        dist = policy.policy_map.get(d.context_key) or {policy.default_action: 1.0}
        expected_r = sum(
            prob * reward_model.get((d.context_key, act), global_mean_reward)
            for act, prob in dist.items()
        )
        dm_vals.append(expected_r)

    n = len(decisions)
    ips = sum(weighted_rewards) / n
    w_sum = sum(weights)
    snips = (sum(weighted_rewards) / w_sum) if w_sum > 0 else 0.0
    dm = mean(dm_vals)
    w_sq_sum = sum(w * w for w in weights)
    ess = (w_sum * w_sum / w_sq_sum) if w_sq_sum > 0 else 0.0
    return round(ips, 4), round(snips, 4), round(dm, 4), round(ess, 2), safety_violations


def split_decisions_temporal(
    decisions: Sequence[HistoricalDecision],
    train_ratio: float = 0.7,
) -> Tuple[List[HistoricalDecision], List[HistoricalDecision]]:
    """Split historical decisions into non-overlapping train/eval slices to prevent in-sample OPE leakage."""
    if not (0.1 <= train_ratio <= 0.9):
        raise ValueError("train_ratio must be in [0.1, 0.9].")
    items = list(decisions)
    if len(items) < 2:
        return items, []
    cut = max(1, min(len(items) - 1, int(len(items) * train_ratio)))
    return items[:cut], items[cut:]


def split_decisions_grouped(
    decisions: Sequence[HistoricalDecision],
    train_ratio: float = 0.7,
) -> Tuple[List[HistoricalDecision], List[HistoricalDecision]]:
    """Split decisions by dataset_version group so the same version never leaks across train and eval."""
    if not (0.1 <= train_ratio <= 0.9):
        raise ValueError("train_ratio must be in [0.1, 0.9].")
    groups: Dict[int, List[HistoricalDecision]] = {}
    for d in decisions:
        groups.setdefault(d.dataset_version, []).append(d)
    sorted_keys = sorted(groups.keys())
    if len(sorted_keys) < 2:
        return list(decisions), []
    cut = max(1, min(len(sorted_keys) - 1, int(len(sorted_keys) * train_ratio)))
    train_keys = set(sorted_keys[:cut])
    train_out = [d for d in decisions if d.dataset_version in train_keys]
    eval_out = [d for d in decisions if d.dataset_version not in train_keys]
    return train_out, eval_out


def _bootstrap_paired_ci95(
    candidate: CandidatePolicy,
    baseline: CandidatePolicy,
    decisions: Sequence[HistoricalDecision],
    reward_model: Dict[Tuple[str, str], float],
    global_mean: float,
    max_weight: float,
    n_bootstrap: int = 200,
    seed: int = 42,
) -> Tuple[Optional[float], Optional[float], Optional[float], Optional[float]]:
    """Deterministic paired bootstrap 95% CI for (SNIPS_c - SNIPS_b) and (DM_c - DM_b)."""
    n = len(decisions)
    if n < 3 or n_bootstrap < 10:
        return None, None, None, None
    rng = random.Random(seed)
    snips_diffs: List[float] = []
    dm_diffs: List[float] = []
    for _ in range(n_bootstrap):
        sample = [decisions[rng.randrange(n)] for _ in range(n)]
        _, sc, dc, _, _ = _evaluate_policy_ope(candidate, sample, reward_model, global_mean, max_weight)
        _, sb, db, _, _ = _evaluate_policy_ope(baseline, sample, reward_model, global_mean, max_weight)
        snips_diffs.append(sc - sb)
        dm_diffs.append(dc - db)
    snips_diffs.sort()
    dm_diffs.sort()
    lo_idx = max(0, int(0.025 * (n_bootstrap - 1)))
    hi_idx = min(n_bootstrap - 1, int(0.975 * (n_bootstrap - 1)))
    return (
        round(snips_diffs[lo_idx], 4),
        round(snips_diffs[hi_idx], 4),
        round(dm_diffs[lo_idx], 4),
        round(dm_diffs[hi_idx], 4),
    )


def _canonical_decisions_payload(decisions: Sequence[HistoricalDecision]) -> List[Dict[str, Any]]:
    return [
        {
            "decision_id": d.decision_id,
            "dataset_version": d.dataset_version,
            "tenant_id": d.tenant_id,
            "domain": d.domain,
            "context_key": d.context_key,
            "available_actions": list(d.available_actions),
            "logged_action": d.logged_action,
            "logged_propensity": d.logged_propensity,
            "reward": d.reward,
            "hard_constraint_violated": d.hard_constraint_violated,
            "verification_passed": d.verification_passed,
            "policy_version": d.policy_version,
        }
        for d in sorted(decisions, key=lambda item: (item.dataset_version, item.decision_id))
    ]


def _canonical_payload_checksum(payload: Sequence[Dict[str, Any]]) -> str:
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _canonical_decisions_checksum(decisions: Sequence[HistoricalDecision]) -> str:
    return _canonical_payload_checksum(_canonical_decisions_payload(decisions))


def _resolve_code_commit_sha() -> str:
    """Resolve current git commit SHA from environment or local repo without failing evaluation."""
    for env_key in ("GIT_COMMIT_SHA", "GITHUB_SHA"):
        val = (os.getenv(env_key) or "").strip()
        if val:
            return val
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            timeout=2,
            text=True,
        ).strip()
        return out or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def evaluate_policy_offline(
    candidate: CandidatePolicy,
    baseline: CandidatePolicy,
    decisions: Sequence[HistoricalDecision],
    max_weight: float = 10.0,
    min_ess: float = 3.0,
    min_sample_count: int = 5,
    max_safety_violation_rate: float = 0.0,
    reward_model_decisions: Optional[Sequence[HistoricalDecision]] = None,
    reward_model_version: str = "empirical_mean_v1",
    require_positive_ci_lower_bound: bool = True,
    require_disjoint_dataset_versions: bool = True,
    available_actions: Optional[Sequence[str]] = None,
    n_bootstrap: int = 200,
    bootstrap_seed: int = 42,
) -> OfflineEvaluationReport:
    """Compare candidate policy against baseline offline with disjoint holdout, CIs, ESS & safety gates."""
    domain_decisions = [d for d in decisions if d.domain == candidate.domain]
    warnings: List[str] = []
    block_reasons: List[str] = []

    if not domain_decisions:
        return OfflineEvaluationReport(
            domain=candidate.domain,
            candidate_version=candidate.version,
            baseline_version=baseline.version,
            policy_version_evaluated=candidate.version,
            reward_model_version=reward_model_version,
            sample_count=0,
            ips_candidate=0.0,
            ips_baseline=0.0,
            snips_candidate=0.0,
            snips_baseline=0.0,
            dm_candidate=0.0,
            dm_baseline=0.0,
            effective_sample_size=0.0,
            snips_improvement=0.0,
            dm_improvement=0.0,
            reward_model_is_out_of_sample=False,
            is_disjoint_evaluation=False,
            candidate_safety_violations=0,
            baseline_safety_violations=0,
            min_sample_count_passed=False,
            min_ess_passed=False,
            safety_threshold_passed=False,
            ci_lower_bound_passed=False,
            passed_safety_gate=False,
            recommended_for_promotion=False,
            promotion_block_reasons=["No historical decisions available for offline evaluation."],
            warnings=["No historical decisions available for offline evaluation."],
        )

    eval_ids = {d.decision_id for d in domain_decisions}
    eval_versions = {d.dataset_version for d in domain_decisions}
    eval_checksum = _canonical_decisions_checksum(domain_decisions)

    # Validate candidate policy actions against explicit or logged available_actions
    action_universe = list(available_actions) if available_actions else sorted(
        {a for d in domain_decisions for a in (d.available_actions or [d.logged_action])}
    )
    action_issues = candidate.validate_against_actions(action_universe)
    if action_issues:
        warnings.extend(action_issues)
        block_reasons.extend(action_issues)

    # Strictly require genuinely disjoint out-of-sample reward_model_decisions for promotion
    if reward_model_decisions is None:
        rm_is_oos = False
        rm_source = domain_decisions
        rm_checksum = eval_checksum
        id_overlap = sorted(eval_ids)
        version_overlap = sorted(eval_versions)
        is_disjoint = False
        msg = (
            "Reward model estimated in-sample (reward_model_decisions missing); "
            "promotion requires genuinely disjoint training and evaluation decisions."
        )
        warnings.append(msg)
        block_reasons.append(msg)
    else:
        rm_source = [d for d in reward_model_decisions if d.domain == candidate.domain]
        if not rm_source:
            rm_is_oos = False
            rm_source = domain_decisions
            rm_checksum = eval_checksum
            id_overlap = sorted(eval_ids)
            version_overlap = sorted(eval_versions)
            is_disjoint = False
            msg = (
                "reward_model_decisions contained no records for this domain; "
                "cannot perform out-of-sample evaluation."
            )
            warnings.append(msg)
            block_reasons.append(msg)
        else:
            rm_is_oos = True
            rm_checksum = _canonical_decisions_checksum(rm_source)
            rm_ids = {d.decision_id for d in rm_source}
            rm_versions = {d.dataset_version for d in rm_source}
            id_overlap = sorted(eval_ids & rm_ids)
            version_overlap = sorted(eval_versions & rm_versions)
            id_disjoint = len(id_overlap) == 0
            ver_disjoint = len(version_overlap) == 0
            if not id_disjoint:
                msg = f"Train/eval decision_id overlap detected ({len(id_overlap)} shared IDs); evaluation is not disjoint."
                warnings.append(msg)
                block_reasons.append(msg)
            if not ver_disjoint:
                msg = f"Train/eval dataset_version overlap detected ({version_overlap}); evaluation may leak dataset-level patterns."
                warnings.append(msg)
                if require_disjoint_dataset_versions:
                    block_reasons.append(msg)
            is_disjoint = id_disjoint and (ver_disjoint or not require_disjoint_dataset_versions)

    buckets: Dict[Tuple[str, str], List[float]] = {}
    for d in rm_source:
        buckets.setdefault((d.context_key, d.logged_action), []).append(d.reward)
    reward_model = {k: mean(v) for k, v in buckets.items()}
    global_mean = mean(d.reward for d in rm_source)

    ips_c, snips_c, dm_c, ess_c, viol_c = _evaluate_policy_ope(
        candidate, domain_decisions, reward_model, global_mean, max_weight
    )
    ips_b, snips_b, dm_b, _ess_b, viol_b = _evaluate_policy_ope(
        baseline, domain_decisions, reward_model, global_mean, max_weight
    )

    snips_imp = round(snips_c - snips_b, 4)
    dm_imp = round(dm_c - dm_b, 4)
    viol_rate = round(viol_c / len(domain_decisions), 4)

    s_ci_lo, s_ci_hi, d_ci_lo, d_ci_hi = _bootstrap_paired_ci95(
        candidate, baseline, domain_decisions, reward_model, global_mean, max_weight, n_bootstrap=n_bootstrap, seed=bootstrap_seed
    )

    # Statistical & safety promotion gates
    min_n_ok = len(domain_decisions) >= min_sample_count
    if not min_n_ok:
        block_reasons.append(f"sample_count ({len(domain_decisions)}) < min_sample_count ({min_sample_count}).")

    ess_ok = ess_c >= min_ess
    if not ess_ok:
        msg = f"ESS ({ess_c}) < min_ess ({min_ess})."
        warnings.append(msg)
        block_reasons.append(msg)

    safety_ok = viol_rate <= max_safety_violation_rate
    if not safety_ok:
        msg = f"Candidate safety violation rate ({viol_rate:.2%}, {viol_c}/{len(domain_decisions)}) exceeds threshold ({max_safety_violation_rate:.2%})."
        warnings.append(msg)
        block_reasons.append(msg)

    if require_positive_ci_lower_bound:
        ci_ok = (s_ci_lo is not None and s_ci_lo > 0.0) or (d_ci_lo is not None and d_ci_lo > 0.0)
        if not ci_ok:
            block_reasons.append(
                f"95% bootstrap CI lower bound not strictly positive (SNIPS CI=[{s_ci_lo}, {s_ci_hi}], DM CI=[{d_ci_lo}, {d_ci_hi}])."
            )
    else:
        ci_ok = True

    observed_pairs = {(d.context_key, d.logged_action) for d in domain_decisions}
    unobserved_support = any(
        (d.context_key, candidate.select_action(d.context_key)) not in observed_pairs
        for d in domain_decisions
    )
    if unobserved_support:
        warnings.append("Candidate selects at least one action with zero logged overlap in evaluation data.")

    point_gain = (snips_imp > 0.0 or dm_imp > 0.0) and (snips_imp >= 0.0)
    if not point_gain:
        block_reasons.append(f"Candidate did not outperform baseline (snips_imp={snips_imp}, dm_imp={dm_imp}).")

    recommended = (
        not action_issues
        and rm_is_oos
        and is_disjoint
        and min_n_ok
        and ess_ok
        and safety_ok
        and ci_ok
        and point_gain
    )
    return OfflineEvaluationReport(
        domain=candidate.domain,
        candidate_version=candidate.version,
        baseline_version=baseline.version,
        policy_version_evaluated=candidate.version,
        reward_model_version=reward_model_version,
        evaluation_params={
            "max_weight": max_weight,
            "min_ess": min_ess,
            "min_sample_count": min_sample_count,
            "max_safety_violation_rate": max_safety_violation_rate,
            "require_positive_ci_lower_bound": require_positive_ci_lower_bound,
            "require_disjoint_dataset_versions": require_disjoint_dataset_versions,
            "n_bootstrap": n_bootstrap,
            "bootstrap_seed": bootstrap_seed,
        },
        bootstrap_seed=bootstrap_seed,
        code_commit_sha=_resolve_code_commit_sha(),
        sample_count=len(domain_decisions),
        ips_candidate=ips_c,
        ips_baseline=ips_b,
        snips_candidate=snips_c,
        snips_baseline=snips_b,
        dm_candidate=dm_c,
        dm_baseline=dm_b,
        effective_sample_size=ess_c,
        snips_improvement=snips_imp,
        dm_improvement=dm_imp,
        snips_improvement_ci95_low=s_ci_lo,
        snips_improvement_ci95_high=s_ci_hi,
        dm_improvement_ci95_low=d_ci_lo,
        dm_improvement_ci95_high=d_ci_hi,
        reward_model_is_out_of_sample=rm_is_oos,
        is_disjoint_evaluation=is_disjoint,
        decision_id_overlap_count=len(id_overlap),
        dataset_version_overlap=version_overlap,
        evaluation_decision_ids=sorted(eval_ids),
        evaluation_dataset_checksum=eval_checksum,
        reward_model_dataset_checksum=rm_checksum,
        candidate_safety_violations=viol_c,
        baseline_safety_violations=viol_b,
        candidate_safety_violation_rate=viol_rate,
        min_sample_count_passed=min_n_ok,
        min_ess_passed=ess_ok,
        safety_threshold_passed=safety_ok,
        ci_lower_bound_passed=ci_ok,
        passed_safety_gate=safety_ok,
        recommended_for_promotion=recommended,
        promotion_block_reasons=block_reasons,
        warnings=warnings,
    )


def evaluate_policy_with_holdout(
    decisions: Sequence[HistoricalDecision],
    domain: str,
    version: str,
    baseline: CandidatePolicy,
    split_mode: str = "grouped",  # grouped | temporal
    train_ratio: float = 0.7,
    min_ess: float = 3.0,
    min_sample_count: int = 5,
    max_safety_violation_rate: float = 0.0,
    reward_model_version: str = "empirical_mean_v1",
    require_positive_ci_lower_bound: bool = True,
    require_disjoint_dataset_versions: bool = True,
) -> Tuple[CandidatePolicy, OfflineEvaluationReport]:
    """Train candidate and DM reward model strictly on train split; evaluate on held-out eval split."""
    domain_ds = [d for d in decisions if d.domain == domain]
    if split_mode == "grouped":
        train_ds, eval_ds = split_decisions_grouped(domain_ds, train_ratio=train_ratio)
    else:
        train_ds, eval_ds = split_decisions_temporal(domain_ds, train_ratio=train_ratio)

    candidate = train_offline_policy(
        decisions=train_ds,
        domain=domain,
        version=version,
        default_action=baseline.default_action,
    )
    report = evaluate_policy_offline(
        candidate=candidate,
        baseline=baseline,
        decisions=eval_ds,
        min_ess=min_ess,
        min_sample_count=min_sample_count,
        max_safety_violation_rate=max_safety_violation_rate,
        reward_model_decisions=train_ds,
        reward_model_version=reward_model_version,
        require_positive_ci_lower_bound=require_positive_ci_lower_bound,
        require_disjoint_dataset_versions=require_disjoint_dataset_versions,
    )
    return candidate, report


ALLOWED_POLICY_APPROVERS = {"admin", "approver"}
GLOBAL_TENANT_ID = "__global__"


def _normalize_policy_tenant(tenant_id: Optional[str]) -> str:
    clean = (tenant_id or "").strip()
    return clean if clean else GLOBAL_TENANT_ID


class PolicyRegistry:
    """SQLite-backed versioned policy registry isolating tenant-specific and global policies."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or Path("data/policy_registry.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_versions (
                    tenant_id TEXT NOT NULL DEFAULT '__global__',
                    domain TEXT NOT NULL,
                    version TEXT NOT NULL,
                    status TEXT NOT NULL,
                    policy_json TEXT NOT NULL,
                    evaluation_json TEXT,
                    evaluation_dataset_json TEXT,
                    evaluation_dataset_checksum TEXT,
                    training_dataset_json TEXT,
                    training_dataset_checksum TEXT,
                    code_commit_sha TEXT,
                    reward_model_version TEXT,
                    approved_by TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (tenant_id, domain, version)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS policy_audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    tenant_id TEXT NOT NULL DEFAULT '__global__',
                    domain TEXT NOT NULL,
                    version TEXT NOT NULL,
                    action TEXT NOT NULL,
                    actor TEXT NOT NULL,
                    detail TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )
            # Safe migration for pre-existing tables without tenant_id or evaluation snapshot columns
            pv_cols = {r[1] for r in conn.execute("PRAGMA table_info(policy_versions)").fetchall()}
            if "tenant_id" not in pv_cols:
                conn.execute("ALTER TABLE policy_versions ADD COLUMN tenant_id TEXT NOT NULL DEFAULT '__global__'")
            if "evaluation_dataset_json" not in pv_cols:
                conn.execute("ALTER TABLE policy_versions ADD COLUMN evaluation_dataset_json TEXT")
            if "evaluation_dataset_checksum" not in pv_cols:
                conn.execute("ALTER TABLE policy_versions ADD COLUMN evaluation_dataset_checksum TEXT")
            if "training_dataset_json" not in pv_cols:
                conn.execute("ALTER TABLE policy_versions ADD COLUMN training_dataset_json TEXT")
            if "training_dataset_checksum" not in pv_cols:
                conn.execute("ALTER TABLE policy_versions ADD COLUMN training_dataset_checksum TEXT")
            if "code_commit_sha" not in pv_cols:
                conn.execute("ALTER TABLE policy_versions ADD COLUMN code_commit_sha TEXT")
            if "reward_model_version" not in pv_cols:
                conn.execute("ALTER TABLE policy_versions ADD COLUMN reward_model_version TEXT")
            al_cols = {r[1] for r in conn.execute("PRAGMA table_info(policy_audit_log)").fetchall()}
            if "tenant_id" not in al_cols:
                conn.execute("ALTER TABLE policy_audit_log ADD COLUMN tenant_id TEXT NOT NULL DEFAULT '__global__'")
            conn.commit()

    def _authorize_policy_scope(
        self,
        tenant_key: str,
        approver_role: str,
        actor_tenant_id: Optional[str] = None,
    ) -> None:
        if approver_role not in ALLOWED_POLICY_APPROVERS:
            raise PermissionError(f"Role '{approver_role}' is not authorized to manage policies.")
        if tenant_key == GLOBAL_TENANT_ID and approver_role != "admin":
            raise PermissionError("Global policy promotion/rollback requires 'admin' role.")
        if (
            tenant_key != GLOBAL_TENANT_ID
            and approver_role != "admin"
            and actor_tenant_id is not None
            and actor_tenant_id != tenant_key
        ):
            raise PermissionError(
                f"Cannot manage policy for tenant '{tenant_key}' from tenant '{actor_tenant_id}'."
            )

    def register_candidate(
        self,
        policy: CandidatePolicy,
        evaluation: OfflineEvaluationReport,
        actor: str = "offline_trainer",
        tenant_id: Optional[str] = None,
        evaluation_decisions: Optional[Sequence[HistoricalDecision]] = None,
        training_decisions: Optional[Sequence[HistoricalDecision]] = None,
    ) -> Dict[str, Any]:
        tkey = _normalize_policy_tenant(tenant_id)
        ts = _utc_now_iso()
        eval_ds_json: Optional[str] = None
        eval_ds_checksum: Optional[str] = evaluation.evaluation_dataset_checksum or None
        if evaluation_decisions is not None:
            domain_eval = [d for d in evaluation_decisions if d.domain == policy.domain]
            payload = _canonical_decisions_payload(domain_eval)
            computed_checksum = _canonical_payload_checksum(payload)
            if evaluation.evaluation_dataset_checksum and computed_checksum != evaluation.evaluation_dataset_checksum:
                raise ValueError(
                    "Provided evaluation_decisions checksum does not match OfflineEvaluationReport.evaluation_dataset_checksum."
                )
            eval_ds_json = json.dumps(payload, sort_keys=True, separators=(",", ":"))
            eval_ds_checksum = computed_checksum

        train_ds_json: Optional[str] = None
        train_ds_checksum: Optional[str] = evaluation.reward_model_dataset_checksum or None
        if training_decisions is not None:
            domain_train = [d for d in training_decisions if d.domain == policy.domain]
            train_payload = _canonical_decisions_payload(domain_train)
            computed_train_checksum = _canonical_payload_checksum(train_payload)
            if evaluation.reward_model_dataset_checksum and computed_train_checksum != evaluation.reward_model_dataset_checksum:
                raise ValueError(
                    "Provided training_decisions checksum does not match OfflineEvaluationReport.reward_model_dataset_checksum."
                )
            train_ds_json = json.dumps(train_payload, sort_keys=True, separators=(",", ":"))
            train_ds_checksum = computed_train_checksum

        commit_sha = evaluation.code_commit_sha or _resolve_code_commit_sha()
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO policy_versions
                (tenant_id, domain, version, status, policy_json, evaluation_json,
                 evaluation_dataset_json, evaluation_dataset_checksum,
                 training_dataset_json, training_dataset_checksum, code_commit_sha,
                 reward_model_version, approved_by, created_at, updated_at)
                VALUES (?, ?, ?, 'candidate', ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                """,
                (
                    tkey,
                    policy.domain,
                    policy.version,
                    policy.model_dump_json(),
                    evaluation.model_dump_json(),
                    eval_ds_json,
                    eval_ds_checksum,
                    train_ds_json,
                    train_ds_checksum,
                    commit_sha,
                    evaluation.reward_model_version,
                    ts,
                    ts,
                ),
            )
            conn.execute(
                "INSERT INTO policy_audit_log (tenant_id, domain, version, action, actor, detail, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    tkey,
                    policy.domain,
                    policy.version,
                    "registered",
                    actor,
                    f"snips_imp={evaluation.snips_improvement}; rm={evaluation.reward_model_version}; oos={evaluation.reward_model_is_out_of_sample}; commit={commit_sha[:12]}",
                    ts,
                ),
            )
            conn.commit()
        return self.get_version(policy.domain, policy.version, tenant_id=tkey)  # type: ignore[return-value]

    def get_version(
        self,
        domain: str,
        version: str,
        tenant_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        tkey = _normalize_policy_tenant(tenant_id)
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                """
                SELECT tenant_id, domain, version, status, policy_json, evaluation_json,
                       evaluation_dataset_json, evaluation_dataset_checksum,
                       training_dataset_json, training_dataset_checksum, code_commit_sha,
                       reward_model_version, approved_by, created_at, updated_at
                FROM policy_versions
                WHERE tenant_id = ? AND domain = ? AND version = ?
                """,
                (tkey, domain, version),
            ).fetchone()
        if not row:
            return None
        pol = CandidatePolicy.model_validate_json(row[4])
        ev = OfflineEvaluationReport.model_validate_json(row[5]) if row[5] else None
        eval_ds = json.loads(row[6]) if row[6] else None
        train_ds = json.loads(row[8]) if row[8] else None
        return {
            "tenant_id": row[0],
            "scope": "global" if row[0] == GLOBAL_TENANT_ID else "tenant",
            "domain": row[1],
            "version": row[2],
            "status": row[3],
            "policy": pol,
            "evaluation": ev,
            "evaluation_dataset": eval_ds,
            "evaluation_dataset_checksum": row[7],
            "training_dataset": train_ds,
            "training_dataset_checksum": row[9],
            "code_commit_sha": row[10],
            "reward_model_version": row[11],
            "approved_by": row[12],
            "created_at": row[13],
            "updated_at": row[14],
            "reproducibility_bundle": {
                "candidate_policy": pol.model_dump(),
                "reward_model_version": row[11],
                "evaluation_params": ev.evaluation_params if ev else {},
                "bootstrap_seed": ev.bootstrap_seed if ev else None,
                "code_commit_sha": row[10],
                "training_dataset_checksum": row[9],
                "evaluation_dataset_checksum": row[7],
                "training_dataset_saved": train_ds is not None,
                "evaluation_dataset_saved": eval_ds is not None,
                "evaluation_report": ev.model_dump() if ev else None,
            },
        }

    def get_active_policy(
        self,
        domain: str,
        tenant_id: Optional[str] = None,
    ) -> Optional[CandidatePolicy]:
        tkey = _normalize_policy_tenant(tenant_id)
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT policy_json FROM policy_versions WHERE tenant_id = ? AND domain = ? AND status = 'active' LIMIT 1",
                (tkey, domain),
            ).fetchone()
        return CandidatePolicy.model_validate_json(row[0]) if row else None

    def get_effective_policy(
        self,
        domain: str,
        tenant_id: Optional[str] = None,
    ) -> Tuple[Optional[CandidatePolicy], Optional[str], str]:
        """Resolve tenant-specific active policy first, falling back to global active policy.

        Returns (policy, scope, effective_tenant_id).
        """
        tkey = _normalize_policy_tenant(tenant_id)
        if tkey != GLOBAL_TENANT_ID:
            tenant_pol = self.get_active_policy(domain, tenant_id=tkey)
            if tenant_pol is not None:
                return tenant_pol, "tenant", tkey
        global_pol = self.get_active_policy(domain, tenant_id=GLOBAL_TENANT_ID)
        if global_pol is not None:
            return global_pol, "global", GLOBAL_TENANT_ID
        return None, None, tkey

    def get_previous_approved_version(
        self,
        domain: str,
        exclude_version: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> Optional[str]:
        """Return the most recently updated approved/rolled_back version within the exact tenant/global scope."""
        tkey = _normalize_policy_tenant(tenant_id)
        with self._lock, sqlite3.connect(self.db_path) as conn:
            if exclude_version is not None:
                row = conn.execute(
                    """
                    SELECT version FROM policy_versions
                    WHERE tenant_id = ? AND domain = ? AND status IN ('approved', 'rolled_back') AND version != ?
                    ORDER BY updated_at DESC LIMIT 1
                    """,
                    (tkey, domain, exclude_version),
                ).fetchone()
            else:
                row = conn.execute(
                    """
                    SELECT version FROM policy_versions
                    WHERE tenant_id = ? AND domain = ? AND status IN ('approved', 'rolled_back')
                    ORDER BY updated_at DESC LIMIT 1
                    """,
                    (tkey, domain),
                ).fetchone()
        return str(row[0]) if row else None

    def approve_policy(
        self,
        domain: str,
        version: str,
        approved_by: str,
        approver_role: str,
        tenant_id: Optional[str] = None,
        actor_tenant_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        tkey = _normalize_policy_tenant(tenant_id)
        self._authorize_policy_scope(tkey, approver_role, actor_tenant_id)
        entry = self.get_version(domain, version, tenant_id=tkey)
        if not entry:
            raise KeyError(f"Policy '{tkey}:{domain}:{version}' not found.")
        with self._lock, sqlite3.connect(self.db_path) as conn:
            reg_row = conn.execute(
                "SELECT actor FROM policy_audit_log WHERE tenant_id = ? AND domain = ? AND version = ? AND action = 'registered' LIMIT 1",
                (tkey, domain, version),
            ).fetchone()
        if reg_row and reg_row[0] == approved_by:
            raise PermissionError("Separation of duties violation: policy registrar cannot approve their own policy.")
        eval_rep: Optional[OfflineEvaluationReport] = entry["evaluation"]
        if eval_rep is None or not eval_rep.passed_safety_gate or not eval_rep.safety_threshold_passed:
            raise ValueError(f"Policy '{tkey}:{domain}:{version}' failed safety gate and cannot be approved.")
        if not eval_rep.reward_model_is_out_of_sample:
            raise ValueError(
                f"Policy '{tkey}:{domain}:{version}' used an in-sample reward model and cannot be approved."
            )
        if eval_rep.decision_id_overlap_count > 0:
            raise ValueError(
                f"Policy '{tkey}:{domain}:{version}' failed disjoint train/eval check "
                f"(decision_id_overlap_count={eval_rep.decision_id_overlap_count}) and cannot be approved."
            )
        if eval_rep.dataset_version_overlap:
            raise ValueError(
                f"Policy '{tkey}:{domain}:{version}' has train/eval dataset_version overlap "
                f"{eval_rep.dataset_version_overlap} and cannot be approved."
            )
        if not eval_rep.is_disjoint_evaluation:
            raise ValueError(
                f"Policy '{tkey}:{domain}:{version}' failed disjoint train/eval check and cannot be approved."
            )
        if not eval_rep.min_sample_count_passed:
            raise ValueError(
                f"Policy '{tkey}:{domain}:{version}' failed minimum sample count gate and cannot be approved."
            )
        if not eval_rep.min_ess_passed:
            raise ValueError(
                f"Policy '{tkey}:{domain}:{version}' failed minimum ESS gate and cannot be approved."
            )
        has_positive_ci = (
            (eval_rep.snips_improvement_ci95_low is not None and eval_rep.snips_improvement_ci95_low > 0.0)
            or (eval_rep.dm_improvement_ci95_low is not None and eval_rep.dm_improvement_ci95_low > 0.0)
        )
        if not eval_rep.ci_lower_bound_passed or not has_positive_ci:
            raise ValueError(
                f"Policy '{tkey}:{domain}:{version}' lacks a strictly positive 95% CI lower bound and cannot be approved."
            )
        if not eval_rep.recommended_for_promotion:
            raise ValueError(
                f"Policy '{tkey}:{domain}:{version}' did not meet promotion criteria and cannot be approved."
            )
        stored_ds = entry["evaluation_dataset"]
        stored_checksum = entry["evaluation_dataset_checksum"]
        if stored_ds is None or not stored_checksum or not eval_rep.evaluation_dataset_checksum:
            raise ValueError(
                f"Policy '{tkey}:{domain}:{version}' is missing a preserved evaluation dataset snapshot/checksum and cannot be approved."
            )
        recomputed_checksum = _canonical_payload_checksum(stored_ds)
        if recomputed_checksum != stored_checksum or recomputed_checksum != eval_rep.evaluation_dataset_checksum:
            raise ValueError(
                f"Policy '{tkey}:{domain}:{version}' evaluation dataset checksum integrity check failed."
            )

        ts = _utc_now_iso()
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE policy_versions SET status = 'approved', approved_by = ?, updated_at = ? WHERE tenant_id = ? AND domain = ? AND version = ?",
                (approved_by, ts, tkey, domain, version),
            )
            conn.execute(
                "INSERT INTO policy_audit_log (tenant_id, domain, version, action, actor, detail, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    tkey,
                    domain,
                    version,
                    "approved",
                    approved_by,
                    f"role={approver_role}; rm={eval_rep.reward_model_version}; eval_checksum={stored_checksum[:12]}",
                    ts,
                ),
            )
            conn.commit()
        return self.get_version(domain, version, tenant_id=tkey)  # type: ignore[return-value]

    def activate_policy(
        self,
        domain: str,
        version: str,
        actor: str,
        tenant_id: Optional[str] = None,
        approver_role: str = "admin",
        actor_tenant_id: Optional[str] = None,
    ) -> CandidatePolicy:
        tkey = _normalize_policy_tenant(tenant_id)
        self._authorize_policy_scope(tkey, approver_role, actor_tenant_id)
        ts = _utc_now_iso()
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT status, policy_json FROM policy_versions WHERE tenant_id = ? AND domain = ? AND version = ?",
                (tkey, domain, version),
            ).fetchone()
            if not row:
                raise KeyError(f"Policy '{tkey}:{domain}:{version}' not found.")
            cur_status, policy_json = row
            if cur_status not in ("approved", "rolled_back"):
                raise ValueError(f"Policy '{tkey}:{domain}:{version}' must be approved before activation (status='{cur_status}').")
            conn.execute(
                "UPDATE policy_versions SET status = 'rolled_back', updated_at = ? WHERE tenant_id = ? AND domain = ? AND status = 'active'",
                (ts, tkey, domain),
            )
            conn.execute(
                "UPDATE policy_versions SET status = 'active', updated_at = ? WHERE tenant_id = ? AND domain = ? AND version = ?",
                (ts, tkey, domain, version),
            )
            conn.execute(
                "INSERT INTO policy_audit_log (tenant_id, domain, version, action, actor, detail, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (tkey, domain, version, "activated", actor, "Promoted to active policy", ts),
            )
            conn.commit()
        return CandidatePolicy.model_validate_json(policy_json)

    def rollback_policy(
        self,
        domain: str,
        target_version: str,
        actor: str,
        reason: str = "",
        tenant_id: Optional[str] = None,
        approver_role: str = "admin",
        actor_tenant_id: Optional[str] = None,
    ) -> CandidatePolicy:
        tkey = _normalize_policy_tenant(tenant_id)
        self._authorize_policy_scope(tkey, approver_role, actor_tenant_id)
        entry = self.get_version(domain, target_version, tenant_id=tkey)
        if not entry:
            raise KeyError(f"Rollback target policy '{tkey}:{domain}:{target_version}' not found.")
        if entry["status"] not in ("approved", "rolled_back", "active"):
            raise ValueError(f"Cannot roll back to unapproved policy '{target_version}' (status='{entry['status']}').")

        ts = _utc_now_iso()
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                "UPDATE policy_versions SET status = 'rolled_back', updated_at = ? WHERE tenant_id = ? AND domain = ? AND status = 'active'",
                (ts, tkey, domain),
            )
            conn.execute(
                "UPDATE policy_versions SET status = 'active', updated_at = ? WHERE tenant_id = ? AND domain = ? AND version = ?",
                (ts, tkey, domain, target_version),
            )
            conn.execute(
                "INSERT INTO policy_audit_log (tenant_id, domain, version, action, actor, detail, timestamp) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (tkey, domain, target_version, "rollback", actor, reason or "Rolled back active policy", ts),
            )
            conn.commit()
        return entry["policy"]

    def get_audit_log(
        self,
        domain: Optional[str] = None,
        tenant_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        clauses: List[str] = []
        params: List[Any] = []
        if tenant_id is not None:
            clauses.append("tenant_id = ?")
            params.append(_normalize_policy_tenant(tenant_id))
        if domain is not None:
            clauses.append("domain = ?")
            params.append(domain)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        with self._lock, sqlite3.connect(self.db_path) as conn:
            rows = conn.execute(
                f"SELECT tenant_id, domain, version, action, actor, detail, timestamp FROM policy_audit_log {where} ORDER BY id ASC",
                tuple(params),
            ).fetchall()
        return [
            {
                "tenant_id": r[0],
                "domain": r[1],
                "version": r[2],
                "action": r[3],
                "actor": r[4],
                "detail": r[5],
                "timestamp": r[6],
            }
            for r in rows
        ]

