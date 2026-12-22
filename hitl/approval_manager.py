"""Central ApprovalManager with strict action/dataset/expiry binding and audit logging."""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from .approval_policy import UnauthorizedActionError, requires_approval

ALLOWED_APPROVER_ROLES = {"admin", "approver"}


class ApprovalRequest(BaseModel):
    approval_id: str
    action: str
    reason: str
    impact: str
    proposed_changes: Dict[str, Any] = Field(default_factory=dict)
    dataset_id: Optional[str] = None
    dataset_version: Optional[int] = None
    request_id: Optional[str] = None
    expires_at: Optional[str] = None  # ISO-8601 UTC
    status: str = "pending"  # pending | approved | rejected | modified | more_evidence | recalculate
    requested_by: str = "agent"


class AuditLogEntry(BaseModel):
    approval_id: str
    action: str
    decision: str
    decided_by: str
    approver_role: str
    timestamp: str


class ApprovalManager:
    """Manages approval requests, strict backend permission enforcement, and audit logs."""

    def __init__(self) -> None:
        self._requests: Dict[str, ApprovalRequest] = {}
        self._audit_log: List[AuditLogEntry] = []

    def create_request(self, req: ApprovalRequest) -> ApprovalRequest:
        if req.approval_id in self._requests:
            raise ValueError(f"Duplicate approval_id '{req.approval_id}' is not allowed.")
        self._requests[req.approval_id] = req
        return req

    def decide(
        self,
        approval_id: str,
        decision: str,
        decided_by: str = "human_reviewer",
        approver_role: str = "admin",
    ) -> ApprovalRequest:
        if approver_role not in ALLOWED_APPROVER_ROLES:
            raise UnauthorizedActionError(f"Role '{approver_role}' is not authorized to decide approvals.")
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
                approver_role=approver_role,
                timestamp=datetime.now(timezone.utc).isoformat(),
            )
        )
        return req

    def enforce(
        self,
        action: str,
        approval_id: Optional[str],
        dataset_id: Optional[str] = None,
        dataset_version: Optional[int] = None,
        request_id: Optional[str] = None,
    ) -> None:
        """Backend gate: strictly binds approval to action, dataset, version, request, and expiry."""
        if not requires_approval(action):
            return
        if not approval_id or approval_id not in self._requests:
            raise UnauthorizedActionError(f"Action '{action}' requires a valid human approval_id.")
        req = self._requests[approval_id]
        if req.status != "approved":
            raise UnauthorizedActionError(f"Action '{action}' is blocked (status='{req.status}').")
        if req.action != action:
            raise UnauthorizedActionError(
                f"Approval '{approval_id}' was issued for '{req.action}', not '{action}'."
            )
        if req.dataset_id is not None and dataset_id is not None and req.dataset_id != dataset_id:
            raise UnauthorizedActionError(
                f"Approval '{approval_id}' bound to dataset '{req.dataset_id}', not '{dataset_id}'."
            )
        if req.dataset_version is not None and dataset_version is not None and req.dataset_version != dataset_version:
            raise UnauthorizedActionError(
                f"Approval '{approval_id}' bound to dataset v{req.dataset_version}, not v{dataset_version}."
            )
        if req.request_id is not None and request_id is not None and req.request_id != request_id:
            raise UnauthorizedActionError(
                f"Approval '{approval_id}' bound to request '{req.request_id}', not '{request_id}'."
            )
        if req.expires_at is not None:
            exp = datetime.fromisoformat(req.expires_at.replace("Z", "+00:00"))
            if datetime.now(timezone.utc) > exp:
                raise UnauthorizedActionError(f"Approval '{approval_id}' has expired.")

    def get_audit_log(self) -> List[AuditLogEntry]:
        return list(self._audit_log)
