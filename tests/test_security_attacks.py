"""Security attack-scenario tests: path traversal, RBAC, data isolation, and stale approvals."""

from pathlib import Path
import pytest

from hitl.approval_manager import ApprovalManager, ApprovalRequest
from hitl.approval_policy import UnauthorizedActionError
from hitl.security import authorize_action, safe_upload_path, verify_approval_binding


def test_path_traversal_blocked(tmp_path: Path):
    with pytest.raises(ValueError, match="Path traversal"):
        safe_upload_path(tmp_path, "../../etc/passwd")

    ok = safe_upload_path(tmp_path, "clean_data.csv")
    assert ok.parent == tmp_path.resolve()


def test_rbac_and_data_isolation():
    # Viewer cannot publish
    with pytest.raises(UnauthorizedActionError):
        authorize_action(role="viewer", action="final_report_publication", dataset_owner="alice", actor="alice")

    # Analyst cannot access another user's dataset
    with pytest.raises(UnauthorizedActionError, match="Data isolation"):
        authorize_action(role="analyst", action="run_analysis", dataset_owner="alice", actor="bob")

    # Owner analyst can run analysis
    authorize_action(role="analyst", action="run_analysis", dataset_owner="alice", actor="alice")


def test_approval_invalidated_on_dataset_version_change():
    verify_approval_binding(approved_dataset_version=1, current_dataset_version=1)
    with pytest.raises(UnauthorizedActionError, match="Approval invalidated"):
        verify_approval_binding(approved_dataset_version=1, current_dataset_version=2)


def test_approval_binding_cross_action_expiry_and_duplicates():
    mgr = ApprovalManager()
    req = ApprovalRequest(
        approval_id="app_report_1",
        action="final_report_publication",
        reason="Publish",
        impact="High",
        dataset_id="ds_1",
        dataset_version=1,
        expires_at="2099-01-01T00:00:00+00:00",
    )
    mgr.create_request(req)

    # Duplicate approval_id rejected
    with pytest.raises(ValueError, match="Duplicate approval_id"):
        mgr.create_request(req)

    from hitl.auth import create_jwt_token

    # Unauthorized approver role rejected
    with pytest.raises(UnauthorizedActionError, match="not authorized"):
        mgr.decide("app_report_1", "approved", create_jwt_token("viewer_user", role="viewer"))

    mgr.decide("app_report_1", "approved", create_jwt_token("admin_user", role="admin"))

    # Cross-action reuse blocked
    with pytest.raises(UnauthorizedActionError, match="issued for 'final_report_publication'"):
        mgr.enforce("external_action", approval_id="app_report_1")

    # Expired approval blocked
    mgr.create_request(
        ApprovalRequest(
            approval_id="app_expired",
            action="external_action",
            reason="Test",
            impact="Low",
            expires_at="2020-01-01T00:00:00+00:00",
        )
    )
    mgr.decide("app_expired", "approved", create_jwt_token("admin_user", role="admin"))
    with pytest.raises(UnauthorizedActionError, match="expired"):
        mgr.enforce("external_action", approval_id="app_expired")


def test_decide_with_verified_jwt_token():
    from hitl.auth import create_jwt_token

    mgr = ApprovalManager()
    mgr.create_request(ApprovalRequest(approval_id="app_jwt", action="external_action", reason="R", impact="I"))
    viewer_tok = create_jwt_token("bob", role="viewer")
    with pytest.raises(UnauthorizedActionError):
        mgr.decide("app_jwt", "approved", viewer_tok)

    admin_tok = create_jwt_token("alice", role="admin")
    req = mgr.decide("app_jwt", "approved", admin_tok)
    assert req.status == "approved"
    assert mgr.get_audit_log()[-1].decided_by == "alice"


def test_jwt_secret_required_at_startup(monkeypatch):
    from hitl.auth import get_jwt_secret

    monkeypatch.delenv("APP_JWT_SECRET", raising=False)
    with pytest.raises(RuntimeError, match="APP_JWT_SECRET"):
        get_jwt_secret()

    monkeypatch.setenv("APP_JWT_SECRET", "too-short")
    with pytest.raises(RuntimeError, match="APP_JWT_SECRET"):
        get_jwt_secret()


def test_publication_blocked_when_verification_failed(tmp_path: Path):
    from orchestration.checkpointing import DurableCheckpointer
    from orchestration.graph import RealEstateWorkflowGraph
    from orchestration.state import AgentState

    graph = RealEstateWorkflowGraph(
        checkpointer=DurableCheckpointer(tmp_path / "cp"),
        approval_manager=ApprovalManager(),
    )
    bad_state = AgentState(
        task_id="t_unverified",
        dataset_ids=["ds_1"],
        user_query="Test",
        verification_result={"passed": False, "status": "BLOCKED"},
    )
    with pytest.raises(PermissionError, match="verification has not passed"):
        graph._finalize_report(bad_state)
    assert bad_state.execution_status == "blocked"
    assert bad_state.final_report is None

