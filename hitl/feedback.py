"""Feedback management for human decisions and assumption updates."""

from datetime import datetime, timezone
from typing import Any, Dict, List
from pydantic import BaseModel


class FeedbackRecord(BaseModel):
    analysis_id: str
    decision: str
    reason: str
    previous_assumption: Dict[str, Any]
    approved_assumption: Dict[str, Any]
    timestamp: str


class FeedbackStore:
    def __init__(self) -> None:
        self._records: List[FeedbackRecord] = []

    def record(
        self,
        analysis_id: str,
        decision: str,
        reason: str,
        previous_assumption: Dict[str, Any],
        approved_assumption: Dict[str, Any],
    ) -> FeedbackRecord:
        rec = FeedbackRecord(
            analysis_id=analysis_id,
            decision=decision,
            reason=reason,
            previous_assumption=previous_assumption,
            approved_assumption=approved_assumption,
            timestamp=datetime.now(timezone.utc).isoformat(),
        )
        self._records.append(rec)
        return rec

    def list_for_analysis(self, analysis_id: str) -> List[FeedbackRecord]:
        return [r for r in self._records if r.analysis_id == analysis_id]

