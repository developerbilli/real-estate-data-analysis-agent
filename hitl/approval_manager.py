"""Central ApprovalManager with backend enforcement and audit logging."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from .approval_policy import UnauthorizedActionError, requires_approval


class ApprovalRequest(BaseModel):
    approval_id: str
    action: str
    reason: str
    impact: str
    proposed_changes: Dict[str, Any] = Field(default_factory=dict)
    status: str = "pending"  # pending | approved | rejected | modified | more_evidence | recalculate
    requested_by: str = "agent"


class AuditLogEntry(BaseModel):
    approval_id: str
    action: str
    decision: str
    decided_by: str
    timestamp: str


class ApprovalManager:
    """Manages approval requests, backend permission enforcement, and audit logs."""

    def __init__(self) -> None:
        self._requests: Dict[str, ApprovalRequest] = {}
        self._audit_log: List[AuditLogEntry] = []

    def create_request(self, req: ApprovalRequest) -> ApprovalRequest:
        self._requests[req.approval_id] = req
        return req

    def decide(
        self,
        approval_id: str,
        decision: str,
        decided_by: str = "human_reviewer",
    ) -> ApprovalRequest:
        if decision not in ("approved", "rejected", "modified", "more_evidence", "recalculate"):
            raise ValueError(f"Unsupported decision: {decision}")
        req = self._requests.get(approval_id)
        if not req:
            raise KeyError(f"ApprovalRequest '{approval_id}' not found.")
        req.status = decision
        self._audit_log.append(
            AuditLogEntry(
                approval_id=approval_id,
                action=req.action,
                decision=decision,
                decided_by=decided_by,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        )
        return req

    def enforce(self, action: str, approval_id: Optional[str]) -> None:
        """Backend gate: model-generated claims never bypass this check."""
        if not requires_approval(action):
            return
        if not approval_id or approval_id not in self._requests:
            raise UnauthorizedActionError(f"Action '{action}' requires a valid human approval_id.")
        if self._requests[approval_id].status != "approved":
            raise UnauthorizedActionError(
                f"Action '{action}' is blocked (status='{self._requests[approval_id].status}')."
            )

    def get_audit_log(self) -> List[AuditLogEntry]:
        return list(self._audit_log)

