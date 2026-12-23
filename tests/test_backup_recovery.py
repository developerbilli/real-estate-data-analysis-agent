"""Online SQLite backup and recovery verification test."""

import sqlite3
from pathlib import Path


def _backup_sqlite(source: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(source) as src, sqlite3.connect(dest) as dst:
        src.backup(dst)


def test_sqlite_online_backup_integrity_and_restore(tmp_path: Path):
    src_db = tmp_path / "live.db"
    backup_db = tmp_path / "backups" / "live.bak.db"
    restored_db = tmp_path / "restored.db"

    with sqlite3.connect(src_db) as conn:
        conn.execute(
            "CREATE TABLE datasets (dataset_id TEXT PRIMARY KEY, owner TEXT NOT NULL, version INTEGER NOT NULL)"
        )
        conn.execute(
            "INSERT INTO datasets (dataset_id, owner, version) VALUES (?, ?, ?)",
            ("ds_001", "alice", 2),
        )
        conn.commit()

    _backup_sqlite(src_db, backup_db)
    with sqlite3.connect(backup_db) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"

    # Simulate data loss on live DB, then restore from backup
    src_db.unlink()
    _backup_sqlite(backup_db, restored_db)
    with sqlite3.connect(restored_db) as conn:
        assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        row = conn.execute("SELECT dataset_id, owner, version FROM datasets WHERE dataset_id = 'ds_001'").fetchone()
    assert row == ("ds_001", "alice", 2)

