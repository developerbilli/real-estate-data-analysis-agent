"""Workflow versioning, composite idempotency keys, resource limits, and safe checkpoint loading."""

import hashlib
from pathlib import Path
from pydantic import BaseModel, ValidationError

from .state import AgentState


class CorruptedCheckpointError(RuntimeError):
    """Raised when a persisted workflow checkpoint is corrupted or unreadable."""


class WorkflowVersionMetadata(BaseModel):
    graph_version: str = "1.0"
    metric_registry_version: str = "1.0"
    model_version: str = "qwen2.5:7b"


class WorkflowLimits(BaseModel):
    max_workflow_seconds: float = 120.0
    max_node_seconds: float = 30.0
    max_llm_calls: int = 5
    max_retries: int = 2
    max_output_chars: int = 4000


def build_idempotency_key(
    dataset_version: int,
    analysis_request_id: str,
    operation_type: str,
    operation_version: str = "1.0",
) -> str:
    raw = f"v{dataset_version}:{analysis_request_id}:{operation_type}:{operation_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def check_checkpoint_compatibility(checkpoint_graph_version: str, current_graph_version: str) -> bool:
    return checkpoint_graph_version.split(".")[0] == current_graph_version.split(".")[0]


def safe_load_checkpoint(checkpoint_path: Path) -> AgentState:
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    try:
        return AgentState.model_validate_json(checkpoint_path.read_text(encoding="utf-8"))
    except (ValidationError, ValueError, OSError) as exc:
        raise CorruptedCheckpointError(f"Corrupted checkpoint at {checkpoint_path}: {exc}") from exc

