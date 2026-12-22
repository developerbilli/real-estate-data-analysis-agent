"""Human review interrupt helper."""

from typing import Any, Dict, Optional

from .approval_manager import ApprovalManager, ApprovalRequest


def pause_for_human_review(
    manager: ApprovalManager,
    approval_id: str,
    action: str,
    reason: str,
    impact: str,
    proposed_changes: Dict[str, Any],
    dataset_id: Optional[str] = None,
    dataset_version: Optional[int] = None,
    request_id: Optional[str] = None,
    requested_by: str = "agent",
) -> ApprovalRequest:
    req = ApprovalRequest(
        approval_id=approval_id,
        action=action,
        reason=reason,
        impact=impact,
        proposed_changes=proposed_changes,
        dataset_id=dataset_id,
        dataset_version=dataset_version,
        request_id=request_id,
        requested_by=requested_by,
        status="pending",
    )
    return manager.create_request(req)
