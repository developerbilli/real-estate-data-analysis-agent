"""Tests for P1 workflow versioning, idempotency keys, and failure recovery."""

from pathlib import Path
import pytest

from orchestration.resilience import (
    CorruptedCheckpointError,
    WorkflowLimits,
    build_idempotency_key,
    check_checkpoint_compatibility,
    safe_load_checkpoint,
)


def test_corrupted_checkpoint_detected_safely(tmp_path: Path):
    bad_cp = tmp_path / "task_bad.json"
    bad_cp.write_text("{corrupted json!!!", encoding="utf-8")
    with pytest.raises(CorruptedCheckpointError):
        safe_load_checkpoint(bad_cp)


def test_workflow_version_compatibility_and_idempotency():
    assert check_checkpoint_compatibility("1.0", "1.2") is True
    assert check_checkpoint_compatibility("1.0", "2.0") is False

    k1 = build_idempotency_key(1, "req-10", "inventory_analysis", "1.0")
    k2 = build_idempotency_key(1, "req-10", "inventory_analysis", "1.0")
    k3 = build_idempotency_key(2, "req-10", "inventory_analysis", "1.0")
    assert k1 == k2
    assert k1 != k3

    limits = WorkflowLimits()
    assert limits.max_retries == 2
    assert limits.max_llm_calls == 5

