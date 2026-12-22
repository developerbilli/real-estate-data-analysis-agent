"""Security attack-scenario tests: path traversal, RBAC, data isolation, and stale approvals."""

from pathlib import Path
import pytest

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

