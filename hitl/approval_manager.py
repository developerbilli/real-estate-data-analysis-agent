"""Central ApprovalManager with strict action/dataset/expiry binding and audit logging."""

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from .approval_policy import UnauthorizedActionError, requires_approval
from .auth import verify_jwt_token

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

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        self._storage_path = storage_path
        self._requests: Dict[str, ApprovalRequest] = {}
        self._audit_log: List[AuditLogEntry] = []
        self._load()

    def _load(self) -> None:
        if not self._storage_path or not self._storage_path.exists():
            return
        raw = json.loads(self._storage_path.read_text(encoding="utf-8"))
        self._requests = {k: ApprovalRequest.model_validate(v) for k, v in raw.get("requests", {}).items()}
        self._audit_log = [AuditLogEntry.model_validate(e) for e in raw.get("audit_log", [])]

    def _save(self) -> None:
        if not self._storage_path:
            return
        self._storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "requests": {k: v.model_dump() for k, v in self._requests.items()},
            "audit_log": [e.model_dump() for e in self._audit_log],
        }
        self._storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_request(self, approval_id: str) -> Optional[ApprovalRequest]:
        return self._requests.get(approval_id)

    def create_request(self, req: ApprovalRequest) -> ApprovalRequest:
        if req.approval_id in self._requests:
            raise ValueError(f"Duplicate approval_id '{req.approval_id}' is not allowed.")
        self._requests[req.approval_id] = req
        self._save()
        return req

    def decide_with_token(
        self,
        approval_id: str,
        decision: str,
        auth_token: str,
    ) -> ApprovalRequest:
        """Authenticate approver identity and role from a verified JWT token."""
        try:
            user_id, role = verify_jwt_token(auth_token)
        except ValueError as exc:
            raise UnauthorizedActionError(f"Invalid approver token: {exc}") from exc
        return self.decide(approval_id=approval_id, decision=decision, decided_by=user_id, approver_role=role)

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
        self._save()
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
