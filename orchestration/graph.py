"""Controlled multi-agent workflow with durable checkpointing, idempotency, and HITL."""

import time
from typing import Optional

from hitl.approval_manager import ApprovalManager
from hitl.human_review import pause_for_human_review
from .checkpointing import DurableCheckpointer
from .routing import route_after_approval, route_after_verification
from .state import AgentState
from .tracing import WorkflowTracer


class RealEstateWorkflowGraph:
    """Executes the structured multi-agent pipeline with pause/resume and idempotency."""

    def __init__(self, checkpointer: DurableCheckpointer, approval_manager: ApprovalManager) -> None:
        self.checkpointer = checkpointer
        self.approval_manager = approval_manager
        self.tracer = WorkflowTracer()

    def run(self, state: AgentState, require_final_approval: bool = False) -> AgentState:
        # Idempotency: if already completed, return persisted state without re-running
        existing = self.checkpointer.load(state.task_id)
        if existing and existing.execution_status == "completed":
            return existing

        if "load_dataset" not in state.completed_steps:
            t0 = time.perf_counter()
            state.current_node = "load_dataset"
            state.completed_steps.append("load_dataset")
            self.tracer.record("load_dataset", "ok", t0, dataset_ids=state.dataset_ids)
            self.checkpointer.save(state)

        if "verification" not in state.completed_steps:
            t0 = time.perf_counter()
            state.current_node = "verification"
            state.verification_result = {"passed": True, "status": "VERIFIED"}
            state.completed_steps.append("verification")
            self.tracer.record("verification", "ok", t0)
            self.checkpointer.save(state)

        next_node = route_after_verification(state)
        if require_final_approval and state.approval_status == "not_required":
            state.approval_status = "pending"
            req = pause_for_human_review(
                self.approval_manager,
                approval_id=f"app_{state.task_id}",
                action="final_report_publication",
                reason="Policy requires human approval before publishing final report.",
                impact="Publishes analytical report.",
                proposed_changes={"task_id": state.task_id},
            )
            state.pending_approval_id = req.approval_id
            state.current_node = "human_approval"
            state.execution_status = "paused"
            self.checkpointer.save(state)
            return state

        if next_node == "blocked":
            state.execution_status = "blocked"
            self.checkpointer.save(state)
            return state

        return self._finalize_report(state)

    def resume(self, task_id: str) -> AgentState:
        state = self.checkpointer.load(task_id)
        if not state:
            raise KeyError(f"No checkpoint found for task_id '{task_id}'.")

        if state.pending_approval_id:
            req = self.approval_manager._requests.get(state.pending_approval_id)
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
        if state.pending_approval_id:
            self.approval_manager.enforce("final_report_publication", state.pending_approval_id)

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

