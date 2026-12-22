"""Immutable dataset storage with SQLite-backed transactional metadata, versioning, and SHA-256."""

import hashlib
import os
import shutil
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .loader import StandardizedDataset


@dataclass
class DatasetMetadata:
    dataset_id: str
    original_filename: str
    upload_timestamp: str
    file_format: str
    version: int
    row_count: int
    column_count: int
    owner: str
    checksum: str
    stored_path: Path


class DuplicateDatasetError(Exception):
    """Raised when an identical dataset is uploaded under 'reject' policy."""


class DatasetStorage:
    """Stores uploaded datasets immutably with transactional SQLite metadata."""

    def __init__(self, storage_root: Path) -> None:
        self.storage_root = storage_root
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.storage_root / "metadata.db"), check_same_thread=False)
        with self._lock, self._conn:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS dataset_versions (
                    dedup_key TEXT PRIMARY KEY,
                    dataset_id TEXT NOT NULL,
                    original_filename TEXT NOT NULL,
                    upload_timestamp TEXT NOT NULL,
                    file_format TEXT NOT NULL,
                    version INTEGER NOT NULL,
                    row_count INTEGER NOT NULL,
                    column_count INTEGER NOT NULL,
                    owner TEXT NOT NULL,
                    checksum TEXT NOT NULL,
                    stored_path TEXT NOT NULL
                )
                """
            )

    @staticmethod
    def compute_checksum(file_path: Path) -> str:
        h = hashlib.sha256()
        with file_path.open("rb") as f:
            for chunk in iter(lambda: f.read(8192), b""):
                h.update(chunk)
        return h.hexdigest()

    def store(
        self,
        source_path: Path,
        dataset: StandardizedDataset,
        owner: str = "system",
        source_id: str = "default",
        duplicate_policy: str = "return_existing",  # return_existing | reject | new_version
    ) -> DatasetMetadata:
        if duplicate_policy not in ("return_existing", "reject", "new_version"):
            raise ValueError(f"Unsupported duplicate_policy: {duplicate_policy}")

        checksum = self.compute_checksum(source_path)
        dedup_key = f"{owner}:{source_id}:{checksum}"
        filename = source_path.name

        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT dataset_id, original_filename, upload_timestamp, file_format, version, "
                "row_count, column_count, owner, checksum, stored_path "
                "FROM dataset_versions WHERE dedup_key = ?",
                (dedup_key,),
            ).fetchone()
            if row:
                if duplicate_policy == "return_existing":
                    return DatasetMetadata(
                        dataset_id=row[0],
                        original_filename=row[1],
                        upload_timestamp=row[2],
                        file_format=row[3],
                        version=row[4],
                        row_count=row[5],
                        column_count=row[6],
                        owner=row[7],
                        checksum=row[8],
                        stored_path=Path(row[9]),
                    )
                if duplicate_policy == "reject":
                    raise DuplicateDatasetError(
                        f"Duplicate upload for owner '{owner}', source '{source_id}' with checksum {checksum[:12]}."
                    )

            prev_ver = self._conn.execute(
                "SELECT COALESCE(MAX(version), 0) FROM dataset_versions WHERE owner = ? AND original_filename = ?",
                (owner, filename),
            ).fetchone()[0]
            version = int(prev_ver) + 1

            dataset_id = f"ds_{uuid.uuid4().hex[:8]}"
            dest_dir = self.storage_root / dataset_id / f"v{version}"
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_path = dest_dir / filename
            shutil.copy2(source_path, dest_path)
            os.chmod(dest_path, 0o444)

            ts = datetime.now(timezone.utc).isoformat()
            store_key = dedup_key if duplicate_policy != "new_version" else f"{dedup_key}:v{version}"
            self._conn.execute(
                "INSERT OR REPLACE INTO dataset_versions VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    store_key,
                    dataset_id,
                    filename,
                    ts,
                    dataset.file_format,
                    version,
                    len(dataset.rows),
                    len(dataset.columns),
                    owner,
                    checksum,
                    str(dest_path),
                ),
            )

        return DatasetMetadata(
            dataset_id=dataset_id,
            original_filename=filename,
            upload_timestamp=ts,
            file_format=dataset.file_format,
            version=version,
            row_count=len(dataset.rows),
            column_count=len(dataset.columns),
            owner=owner,
            checksum=checksum,
            stored_path=dest_path,
        )
