"""Phase 16: Immutable LearningRecord schema, append-only feedback events, and SQLite LearningRecordStore."""

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class LearningRecord(BaseModel):
    decision_id: str
    dataset_version: int
    business_objective: str
    tenant_id: str = "default"
    domain: str = "general"
    available_actions: List[str] = Field(default_factory=list)
    propensity: Optional[float] = None
    context: Dict[str, Any] = Field(default_factory=dict)
    selected_action: Dict[str, Any] = Field(default_factory=dict)
    executed_action: Optional[Dict[str, Any]] = None
    execution_mode: str = "active"  # active | shadow
    shadow_recommended_action: Optional[Dict[str, Any]] = None
    shadow_policy_version: Optional[str] = None
    shadow_propensity: Optional[float] = None
    verification: Dict[str, Any] = Field(default_factory=dict)
    human_feedback: Dict[str, Any] = Field(default_factory=dict)
    business_outcome: Dict[str, Any] = Field(default_factory=dict)
    policy_version: str = "policy_v1"
    created_at: str = Field(default_factory=_utc_now_iso)


class FeedbackEvent(BaseModel):
    event_id: str = Field(default_factory=lambda: f"fb_{uuid.uuid4().hex[:12]}")
    decision_id: str
    event_type: str  # recommendation_accepted | recommendation_rejected | analyst_correction | verification_outcome | business_outcome
    tenant_id: str = "default"
    submitted_by: str = "system"
    payload: Dict[str, Any] = Field(default_factory=dict)
    created_at: str = Field(default_factory=_utc_now_iso)


VALID_EVENT_TYPES = {
    "recommendation_accepted",
    "recommendation_rejected",
    "analyst_correction",
    "verification_outcome",
    "business_outcome",
}


class LearningRecordStore:
    """Append-only SQLite store for decisions and delayed feedback/correction/outcome events."""

    def __init__(self, db_path: Optional[Path] = None) -> None:
        self.db_path = db_path or Path("data/learning_records.db")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS learning_records (
                    decision_id TEXT PRIMARY KEY,
                    dataset_version INTEGER NOT NULL,
                    business_objective TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    payload_json TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS feedback_events (
                    event_id TEXT PRIMARY KEY,
                    decision_id TEXT NOT NULL,
                    event_type TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    submitted_by TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_feedback_decision ON feedback_events (decision_id)"
            )
            conn.commit()

    def save(self, record: LearningRecord) -> None:
        """Append an immutable LearningRecord. Duplicate decision_id raises sqlite3.IntegrityError."""
        if record.propensity is not None and not (0.0 < record.propensity <= 1.0):
            raise ValueError(f"propensity must be in (0.0, 1.0], got {record.propensity}.")
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT INTO learning_records
                (decision_id, dataset_version, business_objective, policy_version, payload_json)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    record.decision_id,
                    record.dataset_version,
                    record.business_objective,
                    record.policy_version,
                    record.model_dump_json(),
                ),
            )
            conn.commit()

    def get(self, decision_id: str) -> Optional[LearningRecord]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            row = conn.execute(
                "SELECT payload_json FROM learning_records WHERE decision_id = ?",
                (decision_id,),
            ).fetchone()
        return LearningRecord.model_validate_json(row[0]) if row else None

    def list_all(self) -> List[LearningRecord]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT payload_json FROM learning_records").fetchall()
        return [LearningRecord.model_validate_json(r[0]) for r in rows]

    def append_feedback(self, event: FeedbackEvent) -> FeedbackEvent:
        """Append an immutable feedback, correction, verification, or business-outcome event."""
        if event.event_type not in VALID_EVENT_TYPES:
            raise ValueError(f"Unsupported event_type '{event.event_type}'. Allowed: {sorted(VALID_EVENT_TYPES)}.")
        with self._lock, sqlite3.connect(self.db_path) as conn:
            exists = conn.execute(
                "SELECT 1 FROM learning_records WHERE decision_id = ?",
                (event.decision_id,),
            ).fetchone()
            if not exists:
                raise KeyError(f"LearningRecord '{event.decision_id}' not found.")
            conn.execute(
                """
                INSERT INTO feedback_events
                (event_id, decision_id, event_type, tenant_id, submitted_by, payload_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event.event_id,
                    event.decision_id,
                    event.event_type,
                    event.tenant_id,
                    event.submitted_by,
                    json.dumps(event.payload),
                    event.created_at,
                ),
            )
            conn.commit()
        return event

    def get_feedback_events(self, decision_id: Optional[str] = None) -> List[FeedbackEvent]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            if decision_id is not None:
                rows = conn.execute(
                    """
                    SELECT event_id, decision_id, event_type, tenant_id, submitted_by, payload_json, created_at
                    FROM feedback_events
                    WHERE decision_id = ?
                    ORDER BY created_at ASC
                    """,
                    (decision_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT event_id, decision_id, event_type, tenant_id, submitted_by, payload_json, created_at
                    FROM feedback_events
                    ORDER BY created_at ASC
                    """
                ).fetchall()
        return [
            FeedbackEvent(
                event_id=r[0],
                decision_id=r[1],
                event_type=r[2],
                tenant_id=r[3],
                submitted_by=r[4],
                payload=json.loads(r[5]),
                created_at=r[6],
            )
            for r in rows
        ]

    def build_learning_dataset(
        self,
        domain: Optional[str] = None,
        tenant_id: Optional[str] = None,
        only_with_feedback: bool = False,
    ) -> List[Dict[str, Any]]:
        """Assemble an offline-RL/bandit-ready learning dataset by joining immutable records with events."""
        records = self.list_all()
        events_by_decision: Dict[str, List[FeedbackEvent]] = {}
        for ev in self.get_feedback_events():
            events_by_decision.setdefault(ev.decision_id, []).append(ev)

        dataset: List[Dict[str, Any]] = []
        for rec in records:
            if domain is not None and rec.domain != domain:
                continue
            if tenant_id is not None and rec.tenant_id != tenant_id:
                continue

            evs = events_by_decision.get(rec.decision_id, [])
            if only_with_feedback and not evs:
                continue

            verification = dict(rec.verification)
            human_feedback = dict(rec.human_feedback)
            business_outcome = dict(rec.business_outcome)
            corrections: List[Dict[str, Any]] = []

            for ev in evs:
                if ev.event_type == "verification_outcome":
                    verification = dict(ev.payload)
                elif ev.event_type in ("recommendation_accepted", "recommendation_rejected"):
                    human_feedback["accepted"] = ev.event_type == "recommendation_accepted"
                    human_feedback["submitted_by"] = ev.submitted_by
                    if ev.payload:
                        human_feedback.update(ev.payload)
                elif ev.event_type == "analyst_correction":
                    human_feedback["correction_required"] = True
                    corrections.append({
                        "event_id": ev.event_id,
                        "submitted_by": ev.submitted_by,
                        "created_at": ev.created_at,
                        **ev.payload,
                    })
                elif ev.event_type == "business_outcome":
                    business_outcome = dict(ev.payload)

            dataset.append({
                "decision_id": rec.decision_id,
                "dataset_version": rec.dataset_version,
                "tenant_id": rec.tenant_id,
                "domain": rec.domain,
                "business_objective": rec.business_objective,
                "context": rec.context,
                "available_actions": rec.available_actions,
                "selected_action": rec.selected_action,
                "executed_action": rec.executed_action or rec.selected_action,
                "execution_mode": rec.execution_mode,
                "shadow_recommended_action": rec.shadow_recommended_action,
                "shadow_policy_version": rec.shadow_policy_version,
                "shadow_propensity": rec.shadow_propensity,
                "propensity": rec.propensity,
                "verification": verification,
                "human_feedback": human_feedback,
                "corrections": corrections,
                "business_outcome": business_outcome,
                "policy_version": rec.policy_version,
                "event_count": len(evs),
                "created_at": rec.created_at,
            })
        return dataset
