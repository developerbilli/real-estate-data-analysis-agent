"""Tests for ingestion idempotency and duplicate-upload policies."""

from pathlib import Path
import pytest

from ingestion.loader import DatasetLoader
from ingestion.storage import DatasetStorage, DuplicateDatasetError

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_ingestion_idempotency_policies(tmp_path: Path):
    loader = DatasetLoader()
    storage = DatasetStorage(tmp_path / "store")
    src = DATA_DIR / "projects.csv"
    ds = loader.load(src)

    m1 = storage.store(src, ds, source_id="erp_feed", duplicate_policy="return_existing")
    m2 = storage.store(src, ds, source_id="erp_feed", duplicate_policy="return_existing")
    assert m1.dataset_id == m2.dataset_id
    assert m1.version == m2.version == 1

    with pytest.raises(DuplicateDatasetError):
        storage.store(src, ds, source_id="erp_feed", duplicate_policy="reject")

    m3 = storage.store(src, ds, source_id="erp_feed", duplicate_policy="new_version")
    assert m3.version == 2
    assert m3.dataset_id != m1.dataset_id

    # Cross-owner isolation: bob uploading identical file gets his own dataset_id
    m_bob = storage.store(src, ds, owner="bob", source_id="erp_feed", duplicate_policy="return_existing")
    assert m_bob.dataset_id != m1.dataset_id

    # Durable persistence across restart
    storage_reloaded = DatasetStorage(tmp_path / "store")
    m_bob_again = storage_reloaded.store(src, ds, owner="bob", source_id="erp_feed", duplicate_policy="return_existing")
    assert m_bob_again.dataset_id == m_bob.dataset_id

