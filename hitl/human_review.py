"""Human review interrupt helper."""

from typing import Any, Dict

from .approval_manager import ApprovalManager, ApprovalRequest


def pause_for_human_review(
    manager: ApprovalManager,
    approval_id: str,
    action: str,
    reason: str,
    impact: str,
    proposed_changes: Dict[str, Any],
) -> ApprovalRequest:
    req = ApprovalRequest(
        approval_id=approval_id,
        action=action,
        reason=reason,
        impact=impact,
        proposed_changes=proposed_changes,
        status="pending",
    )
    return manager.create_request(req)

