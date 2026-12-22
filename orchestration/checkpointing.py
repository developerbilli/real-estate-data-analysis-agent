"""Durable JSON checkpointer for workflow persistence and idempotency."""

import json
from pathlib import Path
from typing import Optional

from .state import AgentState


class DurableCheckpointer:
    """Persists AgentState to disk so workflows can pause and resume safely."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, task_id: str) -> Path:
        return self.checkpoint_dir / f"{task_id}.json"

    def save(self, state: AgentState) -> None:
        self._path(state.task_id).write_text(state.model_dump_json(indent=2), encoding="utf-8")

    def load(self, task_id: str) -> Optional[AgentState]:
        p = self._path(task_id)
        if not p.exists():
            return None
        return AgentState.model_validate_json(p.read_text(encoding="utf-8"))

