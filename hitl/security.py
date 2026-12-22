"""Security controls: RBAC, dataset isolation, path-traversal defense, and approval version binding."""

from pathlib import Path
from typing import Dict, Set

from .approval_policy import UnauthorizedActionError

ROLE_PERMISSIONS: Dict[str, Set[str]] = {
    "viewer": {"read_report"},
    "analyst": {"read_report", "upload_dataset", "run_analysis", "export_csv"},
    "approver": {"read_report", "upload_dataset", "run_analysis", "export_csv", "approve_action"},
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


import zipfile


def verify_approval_binding(approved_dataset_version: int, current_dataset_version: int) -> None:
    if approved_dataset_version != current_dataset_version:
        raise UnauthorizedActionError(
            f"Approval invalidated: approved for dataset v{approved_dataset_version}, "
            f"but current dataset is v{current_dataset_version}."
        )


def validate_archive_resource_limits(
    path: Path,
    max_uncompressed_bytes: int = 100 * 1024 * 1024,
    max_entries: int = 500,
    max_ratio: float = 100.0,
) -> None:
    """Reject malformed ZIP-based documents (.xlsx/.docx) and decompression bombs before parsing."""
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Malformed or unsupported compressed document: '{path.name}'.")
    with zipfile.ZipFile(path, "r") as zf:
        infos = zf.infolist()
        if len(infos) > max_entries:
            raise ValueError(f"Archive contains {len(infos)} entries, exceeding limit ({max_entries}).")
        total_uncompressed = sum(info.file_size for info in infos)
        total_compressed = max(1, sum(info.compress_size for info in infos))
        if total_uncompressed > max_uncompressed_bytes:
            raise ValueError(
                f"Archive expands to {total_uncompressed} bytes, exceeding limit ({max_uncompressed_bytes})."
            )
        ratio = total_uncompressed / total_compressed
        if ratio > max_ratio:
            raise ValueError(
                f"Archive compression ratio ({ratio:.1f}x) exceeds safety limit ({max_ratio:.1f}x)."
            )

