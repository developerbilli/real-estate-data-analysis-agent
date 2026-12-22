"""Durable JSON checkpointer for workflow persistence and idempotency."""

import json
import os
import re
import uuid
from pathlib import Path
from typing import Optional

from .state import AgentState

SAFE_TASK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")


class DurableCheckpointer:
    """Persists AgentState atomically to disk so workflows can pause and resume safely."""

    def __init__(self, checkpoint_dir: Path) -> None:
        self.checkpoint_dir = checkpoint_dir
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def _path(self, task_id: str) -> Path:
        if not SAFE_TASK_ID_RE.match(task_id):
            raise ValueError(f"Invalid task_id '{task_id}': must match [A-Za-z0-9_-]+.")
        return self.checkpoint_dir / f"{task_id}.json"

    def save(self, state: AgentState) -> None:
        target = self._path(state.task_id)
        tmp = target.with_name(f"{state.task_id}.{uuid.uuid4().hex}.tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.write(state.model_dump_json(indent=2))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, target)

    def load(self, task_id: str) -> Optional[AgentState]:
        p = self._path(task_id)
        if not p.exists():
            return None
        return AgentState.model_validate_json(p.read_text(encoding="utf-8"))

