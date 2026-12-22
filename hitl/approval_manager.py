"""Central ApprovalManager with SQLite-backed transactional state, JWT auth, and audit logging."""

import json
import sqlite3
import threading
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
    """Manages approval requests with atomic SQLite transactions and state-transition guards."""

    def __init__(self, storage_path: Optional[Path] = None) -> None:
        self._lock = threading.RLock()
        self._storage_path = storage_path
        if storage_path is not None:
            storage_path.parent.mkdir(parents=True, exist_ok=True)
            self._db_target = str(storage_path.with_suffix(".db"))
            self._conn = sqlite3.connect(self._db_target, check_same_thread=False)
        else:
            self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._init_db()

    def _init_db(self) -> None:
        with self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS approvals (
                    approval_id TEXT PRIMARY KEY,
                    action TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    impact TEXT NOT NULL,
                    proposed_changes TEXT NOT NULL,
                    dataset_id TEXT,
                    dataset_version INTEGER,
                    request_id TEXT,
                    expires_at TEXT,
                    status TEXT NOT NULL,
                    requested_by TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_log (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    approval_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    decided_by TEXT NOT NULL,
                    approver_role TEXT NOT NULL,
                    timestamp TEXT NOT NULL
                )
                """
            )

    def _save(self) -> None:
        # Kept for backward-compatible callers; SQLite commits on each transaction.
        pass

    def get_request(self, approval_id: str) -> Optional[ApprovalRequest]:
        with self._lock:
            row = self._conn.execute(
                "SELECT approval_id, action, reason, impact, proposed_changes, dataset_id, "
                "dataset_version, request_id, expires_at, status, requested_by "
                "FROM approvals WHERE approval_id = ?",
                (approval_id,),
            ).fetchone()
        if not row:
            return None
        return ApprovalRequest(
            approval_id=row[0],
            action=row[1],
            reason=row[2],
            impact=row[3],
            proposed_changes=json.loads(row[4]),
            dataset_id=row[5],
            dataset_version=row[6],
            request_id=row[7],
            expires_at=row[8],
            status=row[9],
            requested_by=row[10],
        )

    def create_request(self, req: ApprovalRequest) -> ApprovalRequest:
        try:
            with self._lock, self._conn:
                self._conn.execute(
                    "INSERT INTO approvals VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                    (
                        req.approval_id,
                        req.action,
                        req.reason,
                        req.impact,
                        json.dumps(req.proposed_changes),
                        req.dataset_id,
                        req.dataset_version,
                        req.request_id,
                        req.expires_at,
                        req.status,
                        req.requested_by,
                    ),
                )
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Duplicate approval_id '{req.approval_id}' is not allowed.") from exc
        return req

    def decide(
        self,
        approval_id: str,
        decision: str,
        auth_token: str,
    ) -> ApprovalRequest:
        """Public approval-decision entry point: requires a verified JWT token."""
        try:
            user_id, role = verify_jwt_token(auth_token)
        except ValueError as exc:
            raise UnauthorizedActionError(f"Invalid approver token: {exc}") from exc
        return self._decide_internal(approval_id=approval_id, decision=decision, decided_by=user_id, approver_role=role)

    def _decide_internal(
        self,
        approval_id: str,
        decision: str,
        decided_by: str,
        approver_role: str,
    ) -> ApprovalRequest:
        if approver_role not in ALLOWED_APPROVER_ROLES:
            raise UnauthorizedActionError(f"Role '{approver_role}' is not authorized to decide approvals.")
        if decision not in ("approved", "rejected", "modified", "more_evidence", "recalculate"):
            raise ValueError(f"Unsupported decision: {decision}")

        ts = datetime.now(timezone.utc).isoformat()
        with self._lock, self._conn:
            req = self.get_request(approval_id)
            if not req:
                raise KeyError(f"ApprovalRequest '{approval_id}' not found.")
            if decided_by == req.requested_by:
                raise UnauthorizedActionError("Separation of duties violation: requester cannot approve their own request.")
            cur = self._conn.execute(
                "UPDATE approvals SET status = ? WHERE approval_id = ? AND status = 'pending'",
                (decision, approval_id),
            )
            if cur.rowcount == 0:
                raise ValueError(f"ApprovalRequest '{approval_id}' is already finalized (status='{req.status}').")
            self._conn.execute(
                "INSERT INTO audit_log (approval_id, action, decision, decided_by, approver_role, timestamp) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (approval_id, req.action, decision, decided_by, approver_role, ts),
            )
        req.status = decision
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
        if not approval_id:
            raise UnauthorizedActionError(f"Action '{action}' requires a valid human approval_id.")
        req = self.get_request(approval_id)
        if not req:
            raise UnauthorizedActionError(f"Action '{action}' requires a valid human approval_id.")
        if req.status != "approved":
            raise UnauthorizedActionError(f"Action '{action}' is blocked (status='{req.status}').")
        if req.action != action:
            raise UnauthorizedActionError(
                f"Approval '{approval_id}' was issued for '{req.action}', not '{action}'."
            )
        if action in ("final_report_publication", "material_data_cleaning"):
            if not req.dataset_id or req.dataset_version is None or not req.request_id:
                raise UnauthorizedActionError(
                    f"Approval '{approval_id}' for '{action}' is missing mandatory dataset/request bindings."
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
        rows = self._conn.execute(
            "SELECT approval_id, action, decision, decided_by, approver_role, timestamp FROM audit_log ORDER BY id ASC"
        ).fetchall()
        return [
            AuditLogEntry(
                approval_id=r[0],
                action=r[1],
                decision=r[2],
                decided_by=r[3],
                approver_role=r[4],
                timestamp=r[5],
            )
            for r in rows
        ]
