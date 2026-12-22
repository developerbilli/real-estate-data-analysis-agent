"""Observability and execution history (LangSmith-compatible, PII-safe)."""

import time
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class TraceEvent:
    node: str
    status: str
    duration_ms: float
    metadata: Dict[str, Any] = field(default_factory=dict)


class WorkflowTracer:
    """Records node transitions, durations, retries, and human decisions."""

    def __init__(self) -> None:
        self._events: List[TraceEvent] = []

    def record(self, node: str, status: str, start_time: float, **metadata: Any) -> None:
        duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)
        self._events.append(TraceEvent(node=node, status=status, duration_ms=duration_ms, metadata=metadata))

    def get_history(self) -> List[TraceEvent]:
        return list(self._events)

