"""Immutable dataset storage with metadata, versioning, and SHA-256 checksums."""

import hashlib
import json
import os
import shutil
import uuid
from dataclasses import asdict, dataclass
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
        self._index_path = self.storage_root / "metadata_index.json"
        self._versions: Dict[str, int] = {}
        self._by_checksum: Dict[str, DatasetMetadata] = {}
        self._load_index()

    def _load_index(self) -> None:
        if not self._index_path.exists():
            return
        raw = json.loads(self._index_path.read_text(encoding="utf-8"))
        self._versions = raw.get("versions", {})
        for k, v in raw.get("by_checksum", {}).items():
            v["stored_path"] = Path(v["stored_path"])
            self._by_checksum[k] = DatasetMetadata(**v)

    def _save_index(self) -> None:
        serialized = {
            "versions": self._versions,
            "by_checksum": {
                k: {**asdict(m), "stored_path": str(m.stored_path)}
                for k, m in self._by_checksum.items()
            },
        }
        self._index_path.write_text(json.dumps(serialized, indent=2), encoding="utf-8")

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
        key = f"{owner}:{source_id}:{checksum}"
        if key in self._by_checksum:
            if duplicate_policy == "return_existing":
                return self._by_checksum[key]
            if duplicate_policy == "reject":
                raise DuplicateDatasetError(
                    f"Duplicate upload for owner '{owner}', source '{source_id}' with checksum {checksum[:12]}."
                )

        filename = source_path.name
        ver_key = f"{owner}:{filename}"
        version = self._versions.get(ver_key, 0) + 1
        self._versions[ver_key] = version

        dataset_id = f"ds_{uuid.uuid4().hex[:8]}"
        dest_dir = self.storage_root / dataset_id / f"v{version}"
        dest_dir.mkdir(parents=True, exist_ok=True)
        dest_path = dest_dir / filename
        shutil.copy2(source_path, dest_path)
        os.chmod(dest_path, 0o444)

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
        self._save_index()
        return meta

