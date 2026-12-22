"""Tests for Phase 10 (HITL & Approval) and Phase 11 (Orchestration & Checkpointing)."""

from pathlib import Path
import pytest

from hitl.approval_manager import ApprovalManager, ApprovalRequest
from hitl.approval_policy import UnauthorizedActionError
from hitl.auth import create_jwt_token
from hitl.feedback import FeedbackStore
from orchestration.checkpointing import DurableCheckpointer
from orchestration.graph import RealEstateWorkflowGraph
from orchestration.state import AgentState


def test_backend_approval_enforcement_and_audit():
    mgr = ApprovalManager()
    with pytest.raises(UnauthorizedActionError):
        mgr.enforce("final_report_publication", approval_id=None)

    mgr.create_request(
        ApprovalRequest(
            approval_id="app_1",
            action="final_report_publication",
            reason="Policy",
            impact="High",
            dataset_id="ds_1",
            dataset_version=1,
            request_id="req_1",
        )
    )
    with pytest.raises(UnauthorizedActionError):
        mgr.enforce("final_report_publication", approval_id="app_1")

    mgr.decide("app_1", "approved", create_jwt_token("director", role="admin"))
    mgr.enforce("final_report_publication", approval_id="app_1")
    assert len(mgr.get_audit_log()) == 1

    fb = FeedbackStore()
    rec = fb.record("task_1", "approved", "Verified", {"threshold": 0.7}, {"threshold": 0.75})
    assert rec.analysis_id == "task_1"


def test_workflow_pause_resume_and_idempotency(tmp_path: Path):
    cp = DurableCheckpointer(tmp_path / "checkpoints")
    mgr = ApprovalManager()
    graph = RealEstateWorkflowGraph(checkpointer=cp, approval_manager=mgr)

    unit_csv = tmp_path / "units.csv"
    unit_csv.write_text("unit_id,project_id,availability_status,price,area_sqft\nU1,P1,Available,5000000,1000\n", encoding="utf-8")

    state = AgentState(task_id="task_100", dataset_ids=["ds_1"], user_query="Compare areas")
    paused = graph.run(state, dataset_path=unit_csv, require_final_approval=True)
    assert paused.execution_status == "paused"
    assert paused.current_node == "human_approval"

    # Human approves
    mgr.decide(paused.pending_approval_id, "approved", create_jwt_token("analyst", role="admin"))
    completed = graph.resume("task_100")
    assert completed.execution_status == "completed"
    assert completed.final_report["status"] == "published"

    # Idempotency: re-running completed task returns persisted state without duplicating steps
    rerun = graph.run(state, require_final_approval=True)
    assert rerun.execution_status == "completed"
    assert len(graph.tracer.get_history()) >= 2


def test_approval_survives_process_restart(tmp_path: Path):
    cp_dir = tmp_path / "checkpoints"
    app_file = tmp_path / "approvals.json"

    unit_csv = tmp_path / "units_restart.csv"
    unit_csv.write_text("unit_id,project_id,availability_status,price,area_sqft\nU1,P1,Available,5000000,1000\n", encoding="utf-8")

    mgr1 = ApprovalManager(storage_path=app_file)
    graph1 = RealEstateWorkflowGraph(checkpointer=DurableCheckpointer(cp_dir), approval_manager=mgr1)
    paused = graph1.run(AgentState(task_id="task_restart", dataset_ids=["ds_1"], user_query="Test"), dataset_path=unit_csv, require_final_approval=True)
    assert paused.execution_status == "paused"

    mgr1.decide(paused.pending_approval_id, "approved", create_jwt_token("admin_1", role="admin"))

    # Simulate process restart with fresh instances
    mgr2 = ApprovalManager(storage_path=app_file)
    graph2 = RealEstateWorkflowGraph(checkpointer=DurableCheckpointer(cp_dir), approval_manager=mgr2)
    resumed = graph2.resume("task_restart")
    assert resumed.execution_status == "completed"
    assert resumed.final_report["status"] == "published"



def test_dataset_version_3_approval_and_paused_idempotency(tmp_path: Path):
    unit_csv = tmp_path / "units_v3.csv"
    unit_csv.write_text("unit_id,project_id,availability_status,price,area_sqft\nU1,P1,Available,5000000,1000\n", encoding="utf-8")

    mgr = ApprovalManager(storage_path=tmp_path / "approvals_v3.db")
    graph = RealEstateWorkflowGraph(checkpointer=DurableCheckpointer(tmp_path / "cp_v3"), approval_manager=mgr)

    paused1 = graph.run(
        AgentState(task_id="task_v3", dataset_ids=["ds_v3"], user_query="Test"),
        dataset_path=unit_csv,
        require_final_approval=True,
        dataset_version=3,
        requested_by="alice",
    )
    assert paused1.execution_status == "paused"
    assert paused1.dataset_version == 3

    # Re-submitting while paused returns the same paused state without duplicate approval error
    paused2 = graph.run(
        AgentState(task_id="task_v3", dataset_ids=["ds_v3"], user_query="Test"),
        dataset_path=unit_csv,
        require_final_approval=True,
        dataset_version=3,
        requested_by="alice",
    )
    assert paused2.execution_status == "paused"
    assert paused2.pending_approval_id == paused1.pending_approval_id

    admin_token = create_jwt_token("admin_user", role="admin")
    mgr.decide(paused1.pending_approval_id, "approved", auth_token=admin_token)
    completed = graph.resume("task_v3")
    assert completed.execution_status == "completed"
    assert completed.final_report["status"] == "published"
