"""Immutable dataset storage with metadata, versioning, and SHA-256 checksums."""

import hashlib
import shutil
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict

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
    """Stores uploaded datasets immutably with SHA-256 idempotency; never overwrites originals."""

    def __init__(self, storage_root: Path) -> None:
        self.storage_root = storage_root
        self.storage_root.mkdir(parents=True, exist_ok=True)
        self._versions: Dict[str, int] = {}
        self._by_checksum: Dict[tuple, DatasetMetadata] = {}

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
        key = (source_id, checksum)
        if key in self._by_checksum:
            if duplicate_policy == "return_existing":
                return self._by_checksum[key]
            if duplicate_policy == "reject":
                raise DuplicateDatasetError(
                    f"Duplicate upload for source '{source_id}' with checksum {checksum[:12]}."
                )

        filename = source_path.name
        version = self._versions.get(filename, 0) + 1
        self._versions[filename] = version

        dataset_id = f"ds_{uuid.uuid4().hex[:8]}"
        dest_dir = self.storage_root / dataset_id / f"v{version}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / filename
        shutil.copy2(source_path, dest_path)

        meta = DatasetMetadata(
            dataset_id=dataset_id,
            original_filename=filename,
            upload_timestamp=datetime.now(timezone.utc).isoformat(),
            file_format=dataset.file_format,
            version=version,
            row_count=len(dataset.rows),
            column_count=len(dataset.columns),
            owner=owner,
            checksum=checksum,
            stored_path=dest_path,
        )
        self._by_checksum[key] = meta
        return meta

