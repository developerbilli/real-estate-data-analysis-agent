"""Controlled multi-agent workflow executing the 12-phase pipeline end-to-end."""

import os
import time
from pathlib import Path
from dataclasses import asdict
from typing import Any, Optional

from pydantic import ValidationError

from benchmarks.benchmark_registry import BenchmarkRegistry
from benchmarks.comparator import BenchmarkComparator
from data_prep.cleaning_pipeline import SAFE_CLEANING_STRATEGIES, run_cleaning_pipeline
from data_prep.eda_engine import build_analysis_ready_dataset
from hitl.approval_manager import ApprovalManager
from hitl.approval_policy import requires_approval
from hitl.human_review import pause_for_human_review
from ingestion.contracts import UnitRecordContract
from ingestion.loader import DatasetLoader
from insights.insight_agent import InsightAgent
from insights.recommendation_engine import RecommendationEngine
from intelligence.forecasting import estimate_monthly_sales_velocity, forecast_inventory_depletion
from metrics.calculator import MetricCalculator
from planning.planner import AnalyticalPlanner
from profiling.profiler import SchemaProfiler
from profiling.quality_gate import DataQualityGate
from risk.risk_scoring import RiskScorer
from verification.layered_verifier import LayeredVerifier
from .checkpointing import DurableCheckpointer
from .routing import route_after_approval, route_after_verification
from .state import AgentState
from .tracing import WorkflowTracer


class RealEstateWorkflowGraph:
    """Executes the structured 12-phase multi-agent pipeline with pause/resume and idempotency."""

    def __init__(
        self,
        checkpointer: DurableCheckpointer,
        approval_manager: ApprovalManager,
        feedback_service: Optional[Any] = None,
        adaptive_controller: Optional[Any] = None,
        benchmark_registry: Optional[BenchmarkRegistry] = None,
    ) -> None:
        self.checkpointer = checkpointer
        self.approval_manager = approval_manager
        self.feedback_service = feedback_service
        self.adaptive_controller = adaptive_controller
        self.benchmark_registry = benchmark_registry or BenchmarkRegistry()
        self.benchmark_comparator = BenchmarkComparator()
        self.tracer = WorkflowTracer()
        self.loader = DatasetLoader()
        self.profiler = SchemaProfiler()
        self.quality_gate = DataQualityGate()
        self.planner = AnalyticalPlanner()
        self.calculator = MetricCalculator()
        self.risk_scorer = RiskScorer()
        self.insight_agent = InsightAgent()
        self.rec_engine = RecommendationEngine()
        self.verifier = LayeredVerifier()

    def run(
        self,
        state: AgentState,
        dataset_path: Optional[Path] = None,
        require_final_approval: bool = False,
        requested_by: str = "agent",
        dataset_version: int = 1,
        business_objective: Optional[str] = None,
        use_llm: Optional[bool] = None,
    ) -> AgentState:
        # Idempotency: if already completed, return persisted state without re-running
        existing = self.checkpointer.load(state.task_id)
        if existing and existing.execution_status in ("completed", "paused") and existing.dataset_version == dataset_version:
            return existing

        state.dataset_version = dataset_version

        rows = []
        if "load_dataset" not in state.completed_steps:
            t0 = time.perf_counter()
            state.current_node = "load_dataset"
            if dataset_path is not None:
                ds = self.loader.load(dataset_path)
                rows = ds.rows
                profiles = self.profiler.profile(ds.columns, rows)
                state.data_profile = {"columns": [p.name for p in profiles], "row_count": len(rows)}
            state.completed_steps.append("load_dataset")
            self.tracer.record("load_dataset", "ok", t0, dataset_ids=state.dataset_ids)
            self.checkpointer.save(state)
        elif dataset_path is not None:
            rows = self.loader.load(dataset_path).rows

        if "metrics_analysis" not in state.completed_steps and rows:
            t0 = time.perf_counter()
            state.current_node = "metrics_analysis"
            plan, _, _ = self.planner.build_plan(state.user_query)
            if plan:
                state.analysis_plan = plan.model_dump()
            if "unit_id" in rows[0] and "availability_status" in rows[0]:
                # Step 1-3: Select cleaning strategy BEFORE cleaning and validate against safety allowlist
                resolved_objective = business_objective or str((state.analysis_plan or {}).get("intent") or "general_analysis")
                candidates = list(SAFE_CLEANING_STRATEGIES)
                if self.adaptive_controller is not None:
                    policy_meta = self.adaptive_controller.choose_strategy(
                        domain="data_cleaning",
                        context_key=resolved_objective,
                        candidates=candidates,
                        tenant_id=requested_by,
                        baseline_action="contract_validation_and_quarantine",
                    )
                else:
                    policy_meta = {
                        "domain": "data_cleaning",
                        "tenant_id": requested_by,
                        "context_key": resolved_objective,
                        "selected_action": "contract_validation_and_quarantine",
                        "propensity": 1.0,
                        "available_actions": candidates,
                        "policy_version": "deterministic_baseline_v1",
                        "source": "deterministic_baseline",
                    }
                chosen_strategy = policy_meta.get("selected_action")
                if chosen_strategy not in SAFE_CLEANING_STRATEGIES:
                    policy_meta["rejected_unsafe_action"] = chosen_strategy
                    chosen_strategy = "contract_validation_and_quarantine"
                    policy_meta["selected_action"] = chosen_strategy
                policy_meta["executed_action"] = chosen_strategy
                state.policy_metadata = policy_meta

                # Step 4: Actually execute the selected cleaning strategy before contract validation
                cleaning_res = run_cleaning_pipeline(rows, strategy=chosen_strategy)
                pre_cleaned_rows = cleaning_res.cleaned_rows

                validated_rows = []
                quarantined = list(cleaning_res.quarantined_rows)
                for r in pre_cleaned_rows:
                    try:
                        c = UnitRecordContract(**r)
                        norm = dict(r)
                        norm["availability_status"] = c.availability_status.capitalize()
                        norm["price"] = float(c.price)
                        norm["area_sqft"] = c.area_sqft
                        validated_rows.append(norm)
                    except ValidationError as exc:
                        quarantined.append({"unit_id": r.get("unit_id"), "error": str(exc)})
                gate_decision = self.quality_gate.evaluate(
                    missing_columns=[],
                    orphan_ids=[],
                    uncertain_normalizations=len(quarantined),
                )
                state.quality_report = {
                    "cleaning_strategy": chosen_strategy,
                    "dataset_checksum": cleaning_res.dataset_checksum,
                    "cleaning_summary": cleaning_res.quality_summary,
                    "quarantined_count": len(quarantined),
                    "valid_count": len(validated_rows),
                    "gate_status": gate_decision.status,
                }
                if gate_decision.status == "BLOCKED":
                    state.verification_result = {
                        "passed": False,
                        "status": "BLOCKED",
                        "failed_layers": ["Layer 1: Data"],
                        "issues": gate_decision.blocking_reasons,
                    }
                    state.execution_status = "blocked"
                    self.checkpointer.save(state)
                    return state
                if not validated_rows:
                    state.verification_result = {
                        "passed": False,
                        "status": "BLOCKED",
                        "failed_layers": ["Layer 1: Data"],
                        "issues": ["All uploaded unit rows failed UnitRecordContract validation."],
                    }
                    state.execution_status = "blocked"
                    self.checkpointer.save(state)
                    return state
                prep_result = build_analysis_ready_dataset(
                    validated_rows,
                    dataset_id=state.dataset_ids[0] if state.dataset_ids else state.task_id,
                )
                rows = prep_result.rows
                if state.data_profile is None:
                    state.data_profile = {}
                state.data_profile["eda"] = prep_result.eda_report.eda
                state.data_profile["eda_report"] = {
                    "discovered_relationships": prep_result.eda_report.discovered_relationships,
                    "limitations": prep_result.eda_report.limitations,
                    "markdown_report": prep_result.eda_report.markdown_report,
                }
                state.data_profile["feature_validation"] = prep_result.feature_validation.model_dump()

                plan_metrics = [
                    m for m in (getattr(plan, "metrics_to_compute", None) or [])
                    if m in self.calculator.IMPLEMENTED_METRICS
                ]
                target_metrics = tuple(plan_metrics) if plan_metrics else (
                    "avg_price", "avg_price_per_sqft", "total_units", "available_units", "sold_units"
                )
                computed = [
                    self.calculator.compute_metric(m, dataset_id=state.task_id, unit_rows=rows).model_dump()
                    for m in target_metrics
                ]
                state.metrics = computed
                # Cohort-level benchmark governance & comparison (never compare blended populations using rows[0])
                bm_results = []
                all_psf_bms = [
                    b for b in self.benchmark_registry.list_all()
                    if b.metric_name == "avg_price_per_sqft"
                ]
                cohorts: dict = {}
                for r in rows:
                    c_loc = str(r.get("locality") or "").strip() or None
                    c_pt = str(r.get("property_type") or "").strip() or None
                    cohorts.setdefault((c_loc, c_pt), []).append(r)

                for (c_loc, c_pt), c_rows in sorted(
                    cohorts.items(), key=lambda kv: (kv[0][0] or "", kv[0][1] or "")
                ):
                    c_metric = self.calculator.compute_metric(
                        "avg_price_per_sqft", dataset_id=state.task_id, unit_rows=c_rows
                    )
                    if c_metric.value is None:
                        continue
                    c_periods = sorted({
                        str(r["transaction_date"])[:7]
                        for r in c_rows
                        if r.get("transaction_date")
                    })
                    c_configs = sorted({
                        str(r["configuration"]).strip()
                        for r in c_rows
                        if r.get("configuration")
                    })
                    c_period = c_periods[-1] if len(c_periods) == 1 else (f"{c_periods[0]}..{c_periods[-1]}" if c_periods else None)
                    c_config = c_configs[0] if len(c_configs) == 1 else None

                    # Match benchmark strictly on cohort locality & property_type (and segment/config if both present)
                    exact_matches = [
                        b for b in all_psf_bms
                        if c_loc and b.location and b.location.strip().lower() == c_loc.lower()
                        and c_pt and b.property_type and b.property_type.strip().lower() == c_pt.lower()
                        and (not b.segment or not c_config or b.segment.strip().lower() == c_config.lower())
                    ]
                    if exact_matches:
                        chosen_bm = exact_matches[0]
                    elif all_psf_bms and (not c_loc or not c_pt):
                        # Refuse to compare a cohort missing required location/property_type metadata
                        chosen_bm = all_psf_bms[0]
                    else:
                        chosen_bm = None

                    comp = self.benchmark_comparator.compare(
                        actual_value=float(c_metric.value),
                        actual_unit=c_metric.unit or "INR/sqft",
                        benchmark=chosen_bm,
                        actual_location=c_loc,
                        actual_property_type=c_pt,
                    )
                    entry = asdict(comp)
                    entry["cohort"] = {
                        "locality": c_loc,
                        "property_type": c_pt,
                        "period": c_period,
                        "configuration": c_config,
                        "sample_size": len(c_rows),
                    }
                    bm_results.append(entry)
                state.benchmarks = bm_results
                risks = self.risk_scorer.evaluate_location_risks(rows)
                state.risks = [r.model_dump() for r in risks]
            elif "project_id" in rows[0] and rows[0].get("extraction_method") == "rule_based_regex":
                # Project-level structured dataset converted from an unstructured document
                p_row = rows[0]
                ds_ref = state.dataset_ids[0] if state.dataset_ids else state.task_id
                proj_metrics = []
                for m_name, col, unit in (
                    ("total_units", "total_units", "units"),
                    ("available_units", "available_units", "units"),
                    ("starting_price_inr", "starting_price_inr", "INR"),
                ):
                    raw_val = p_row.get(col)
                    if raw_val not in (None, ""):
                        proj_metrics.append({
                            "metric_name": m_name,
                            "value": float(raw_val),
                            "unit": unit,
                            "dataset_id": ds_ref,
                            "source_columns": [col],
                            "formula": f"extracted_project.{col}",
                            "status": "needs_human_review",
                            "limitations": ["Extracted from unstructured document via rule-based regex; confirm against source."],
                        })
                state.metrics = proj_metrics
                review_items = [x for x in str(p_row.get("review_fields") or "").split(";") if x]
                state.quality_report = {
                    "dataset_level": "project_level_unstructured",
                    "needs_human_review": str(p_row.get("needs_human_review")).lower() == "true",
                    "review_fields": review_items,
                    "source_file": p_row.get("source_file"),
                    "extraction_method": p_row.get("extraction_method"),
                }
            state.completed_steps.append("metrics_analysis")
            self.tracer.record("metrics_analysis", "ok", t0)
            self.checkpointer.save(state)

        if "insight_generation" not in state.completed_steps:
            t0 = time.perf_counter()
            state.current_node = "insight_generation"
            metrics_map = {m["metric_name"]: m for m in state.metrics if "metric_name" in m}
            resolved_use_llm = (
                os.getenv("ENABLE_LIVE_LLM", "false").lower() == "true"
                if use_llm is None
                else bool(use_llm)
            )
            insights = self.insight_agent.generate_insights(
                metrics=metrics_map, risks=state.risks, use_llm=resolved_use_llm
            )
            state.insights = [i.model_dump() for i in insights]
            recs = self.rec_engine.generate_recommendations(insights)
            resolved_objective = business_objective or str((state.analysis_plan or {}).get("intent") or "general_analysis")
            if self.adaptive_controller is not None:
                recs = self.adaptive_controller.personalize_recommendations(
                    recommendations=recs,
                    business_objective=resolved_objective,
                    tenant_id=requested_by,
                )
            state.recommendations = recs
            avail_val = (metrics_map.get("available_units") or {}).get("value")
            if avail_val is not None:
                obs_velocity, vel_source = estimate_monthly_sales_velocity(rows)
                fc = forecast_inventory_depletion(
                    available_units=int(avail_val),
                    monthly_sales_velocity=obs_velocity,
                    velocity_source=vel_source,
                )
                state.forecast_summary = fc.model_dump()
            state.completed_steps.append("insight_generation")
            self.tracer.record("insight_generation", "ok", t0)
            self.checkpointer.save(state)

        if "verification" not in state.completed_steps:
            t0 = time.perf_counter()
            state.current_node = "verification"
            if rows and state.metrics and "unit_id" in rows[0]:
                rep_metrics = {m["metric_name"]: m["value"] for m in state.metrics if m.get("value") is not None}
                valid_pids = {str(r.get("project_id", "")) for r in rows}
                bm_tiers = [b.get("confidence_tier") for b in state.benchmarks if b.get("confidence_tier")]
                v_res = self.verifier.verify_all(
                    unit_rows=rows,
                    reported_metrics=rep_metrics,
                    valid_project_ids=valid_pids,
                    insight_texts=[i.get("summary", "") for i in state.insights if i.get("summary")],
                    benchmark_tier=bm_tiers[0] if bm_tiers else None,
                )
                state.verification_result = v_res.model_dump()
            elif rows and rows[0].get("extraction_method") == "rule_based_regex":
                # Honest review gate: rule-based unstructured extractions always require human confirmation
                review_fields = [x for x in str(rows[0].get("review_fields") or "").split(";") if x]
                state.verification_result = {
                    "passed": False,
                    "status": "NEEDS_HUMAN_REVIEW",
                    "failed_layers": ["Layer 1: Data"],
                    "issues": [
                        f"Project-level dataset extracted from '{rows[0].get('source_file')}' via rule-based regex requires human verification before publication."
                    ] + ([f"Fields flagged for review: {review_fields}"] if review_fields else []),
                }
            else:
                state.verification_result = {
                    "passed": False,
                    "status": "BLOCKED",
                    "failed_layers": ["Layer 1: Data"],
                    "issues": ["Missing unit rows or computed metrics for verification."],
                }
            state.completed_steps.append("verification")
            self.tracer.record("verification", "ok", t0)
            if self.feedback_service is not None:
                dec_id = f"dec_{state.task_id}"
                vr = state.verification_result or {}
                if self.feedback_service.store.get(dec_id) is None:
                    dq_pct = (
                        (state.data_profile or {})
                        .get("eda", {})
                        .get("categories", {})
                        .get("data_quality", {})
                        .get("completeness_pct", 0.0)
                    )
                    pm = state.policy_metadata or {}
                    exec_name = pm.get("executed_action") or pm.get("selected_action") or "contract_validation_and_quarantine"
                    shadow_rec = pm.get("shadow_recommendation")
                    shadow_action_obj = (
                        {"cleaning_strategy": shadow_rec["selected_action"]}
                        if isinstance(shadow_rec, dict) and shadow_rec.get("selected_action")
                        else None
                    )
                    self.feedback_service.record_decision(
                        decision_id=dec_id,
                        dataset_version=state.dataset_version,
                        business_objective=business_objective or str((state.analysis_plan or {}).get("intent") or "general_analysis"),
                        domain="data_cleaning",
                        context={
                            "query": state.user_query,
                            "dataset_ids": state.dataset_ids,
                            "context_key": pm.get("context_key") or business_objective or str((state.analysis_plan or {}).get("intent") or "general_analysis"),
                        },
                        selected_action={"cleaning_strategy": exec_name},
                        executed_action={"cleaning_strategy": exec_name},
                        execution_mode=str(pm.get("mode") or "active"),
                        shadow_recommended_action=shadow_action_obj,
                        shadow_policy_version=shadow_rec.get("policy_version") if isinstance(shadow_rec, dict) else None,
                        shadow_propensity=shadow_rec.get("propensity") if isinstance(shadow_rec, dict) else None,
                        available_actions=pm.get("available_actions") or ["drop_incomplete", "impute_cohort", "contract_validation_and_quarantine"],
                        propensity=pm.get("propensity", 1.0),
                        tenant_id=requested_by,
                        policy_version=pm.get("policy_version"),
                    )
                    self.feedback_service.record_verification_outcome(
                        decision_id=dec_id,
                        passed=bool(vr.get("passed", False)),
                        data_quality_score=max(0.0, min(1.0, float(dq_pct) / 100.0)),
                        failed_layers=list(vr.get("failed_layers") or []),
                        hard_constraint_violated=not bool(vr.get("passed", False)),
                    )
                    if self.adaptive_controller is not None:
                        if getattr(self.adaptive_controller, "mode", "shadow") == "active":
                            drift_out = self.adaptive_controller.promote_or_rollback_on_drift(
                                domain="data_cleaning",
                                actor="workflow_drift_monitor",
                                tenant_id=requested_by,
                                approver_role="approver",
                                actor_tenant_id=requested_by,
                            )
                        else:
                            drift_out = {
                                "drift_report": self.adaptive_controller.monitor_policy_drift(
                                    domain="data_cleaning",
                                    tenant_id=requested_by,
                                ).model_dump(),
                                "rolled_back": False,
                            }
                        if state.policy_metadata is None:
                            state.policy_metadata = {}
                        state.policy_metadata["drift_check"] = drift_out
            self.checkpointer.save(state)

        next_node = route_after_verification(state)
        if next_node == "blocked":
            state.execution_status = "blocked"
            self.checkpointer.save(state)
            return state

        if (require_final_approval or requires_approval("final_report_publication")) and state.approval_status == "not_required":
            state.approval_status = "pending"
            req = pause_for_human_review(
                self.approval_manager,
                approval_id=f"app_{state.task_id}",
                action="final_report_publication",
                reason="Policy requires human approval before publishing final report.",
                impact="Publishes analytical report.",
                proposed_changes={"task_id": state.task_id, "dataset_ids": state.dataset_ids},
                dataset_id=state.dataset_ids[0] if state.dataset_ids else None,
                dataset_version=state.dataset_version,
                request_id=state.task_id,
                requested_by=requested_by,
            )
            state.pending_approval_id = req.approval_id
            state.current_node = "human_approval"
            state.execution_status = "paused"
            self.checkpointer.save(state)
            return state

        return self._finalize_report(state)

    def resume(self, task_id: str) -> AgentState:
        state = self.checkpointer.load(task_id)
        if not state:
            raise KeyError(f"No checkpoint found for task_id '{task_id}'.")

        if state.pending_approval_id:
            req = self.approval_manager.get_request(state.pending_approval_id)
            if req:
                state.approval_status = req.status

        next_node = route_after_approval(state)
        if next_node == "blocked":
            state.execution_status = "blocked"
            self.checkpointer.save(state)
            return state
        if next_node == "human_approval":
            return state

        return self._finalize_report(state)

    def _finalize_report(self, state: AgentState) -> AgentState:
        t0 = time.perf_counter()
        if not (state.verification_result and state.verification_result.get("passed") is True):
            state.execution_status = "blocked"
            self.checkpointer.save(state)
            raise PermissionError("Cannot publish report: verification has not passed.")

        self.approval_manager.enforce(
            "final_report_publication",
            state.pending_approval_id,
            dataset_id=state.dataset_ids[0] if state.dataset_ids else None,
            dataset_version=state.dataset_version,
            request_id=state.task_id,
        )

        state.current_node = "report_generation"
        state.final_report = {
            "task_id": state.task_id,
            "query": state.user_query,
            "verification": state.verification_result,
            "status": "published",
        }
        state.execution_status = "completed"
        if "report_generation" not in state.completed_steps:
            state.completed_steps.append("report_generation")
        self.tracer.record("report_generation", "ok", t0)
        self.checkpointer.save(state)
        return state
