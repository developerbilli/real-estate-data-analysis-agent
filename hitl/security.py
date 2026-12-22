"""Security controls: RBAC, dataset isolation, path-traversal defense, and approval version binding."""

from pathlib import Path
from typing import Dict, Set

from .approval_policy import UnauthorizedActionError

ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "viewer": {"read_report"},
    "analyst": {"read_report", "upload_dataset", "run_analysis", "export_csv"},
    "admin": {"read_report", "upload_dataset", "run_analysis", "export_csv", "final_report_publication", "approve_action"},
}


def authorize_action(role: str, action: str, dataset_owner: str, actor: str) -> None:
    allowed = ROLE_PERMISSIONS.get(role, set())
    if action not in allowed:
        raise UnauthorizedActionError(f"Role '{role}' is not permitted to perform '{action}'.")
    if role != "admin" and dataset_owner != actor:
        raise UnauthorizedActionError(f"Data isolation violation: '{actor}' cannot access '{dataset_owner}' dataset.")


def safe_upload_path(base_dir: Path, filename: str) -> Path:
    if not filename or ".." in filename or "/" in filename or "\\" in filename:
        raise ValueError(f"Path traversal or invalid filename rejected: '{filename}'.")
    resolved_base = base_dir.resolve()
    target = (resolved_base / filename).resolve()
    if resolved_base not in target.parents:
        raise ValueError(f"Path escapes upload directory: '{filename}'.")
    return target


def verify_approval_binding(approved_dataset_version: int, current_dataset_version: int) -> None:
    if approved_dataset_version != current_dataset_version:
        raise UnauthorizedActionError(
            f"Approval invalidated: approved for dataset v{approved_dataset_version}, "
            f"but current dataset is v{current_dataset_version}."
        )

