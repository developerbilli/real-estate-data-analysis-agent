"""Structured LearningRecord schema and durable SQLite store for RL & offline evaluation."""

import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field


class LearningRecord(BaseModel):
    decision_id: str
    dataset_version: int
    business_objective: str
    context: Dict[str, Any] = Field(default_factory=dict)
    selected_action: Dict[str, Any] = Field(default_factory=dict)
    verification: Dict[str, Any] = Field(default_factory=dict)
    human_feedback: Dict[str, Any] = Field(default_factory=dict)
    business_outcome: Dict[str, Any] = Field(default_factory=dict)
    policy_version: str = "policy_v1"


class LearningRecordStore:
    """Persists every bounded decision, verification outcome, and human feedback in SQLite."""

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
            conn.commit()

    def save(self, record: LearningRecord) -> None:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO learning_records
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

    def list_all(self) -> List[LearningRecord]:
        with self._lock, sqlite3.connect(self.db_path) as conn:
            rows = conn.execute("SELECT payload_json FROM learning_records").fetchall()
        return [LearningRecord.model_validate_json(r[0]) for r in rows]

