"""Security tests: password hashing upgrade, ZIP-bomb guards, concurrent policy updates & cross-tenant isolation."""

import hashlib
import io
import sqlite3
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from hitl.auth import (
    get_active_password_hasher,
    hash_password,
    needs_rehash,
    verify_password,
    verify_password_and_rehash,
)
from hitl.security import validate_archive_resource_limits
from learning.adaptive_controller import AdaptivePolicyController
from learning.feedback_service import FeedbackLearningService
from learning.offline_rl import (
    CandidatePolicy,
    PolicyRegistry,
    build_historical_decision_dataset,
    evaluate_policy_offline,
)


def test_password_hashing_upgrade_and_legacy_verification():
    hashed = hash_password("StrongPass123!")
    assert hashed.startswith("pbkdf2_sha256$600000$") or hashed.startswith("$argon2")
    assert verify_password("StrongPass123!", hashed) is True
    assert verify_password("WrongPass123!", hashed) is False

    # Legacy 100,000-iteration `<salt_hex>:<dk_hex>` hash still verifies cleanly and flags rehash
    salt = b"0123456789abcdef"
    dk = hashlib.pbkdf2_hmac("sha256", b"LegacyPass123", salt, 100_000)
    legacy = f"{salt.hex()}:{dk.hex()}"
    assert verify_password("LegacyPass123", legacy) is True
    assert verify_password("WrongLegacy", legacy) is False
    assert needs_rehash(legacy) is True
    assert needs_rehash(hashed) is False

    # Lower-iteration versioned PBKDF2 hash also triggers rehash
    low_dk = hashlib.pbkdf2_hmac("sha256", b"LegacyPass123", salt, 200_000)
    low_pbkdf2 = f"pbkdf2_sha256$200000${salt.hex()}${low_dk.hex()}"
    assert needs_rehash(low_pbkdf2) is True
    ok_bad, new_bad = verify_password_and_rehash("WrongPass", low_pbkdf2)
    assert ok_bad is False and new_bad is None
    ok_good, new_good = verify_password_and_rehash("LegacyPass123", low_pbkdf2)
    assert ok_good is True and new_good is not None
    assert new_good.startswith("$argon2id$") or new_good.startswith("pbkdf2_sha256$600000$")
    assert verify_password("LegacyPass123", new_good) is True


def test_login_auto_rehashes_legacy_password_only_on_success(tmp_path: Path, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "DATASET_DB_PATH", tmp_path / "rehash.db")
    app_module._init_dataset_db()
    app_module._ensure_security_tables()

    salt = b"fedcba9876543210"
    legacy_dk = hashlib.pbkdf2_hmac("sha256", b"MigrateMe123!", salt, 100_000)
    legacy_hash = f"{salt.hex()}:{legacy_dk.hex()}"
    with sqlite3.connect(tmp_path / "rehash.db") as conn:
        conn.execute(
            "INSERT INTO users (user_id, password_hash, role) VALUES (?, ?, ?)",
            ("legacy_user", legacy_hash, "analyst"),
        )
        conn.commit()

    client = app_module.app.test_client()
    # Failed login must NOT mutate the stored hash
    r_fail = client.post("/api/auth/login", json={"user_id": "legacy_user", "password": "WrongPassword!"})
    assert r_fail.status_code == 401
    with sqlite3.connect(tmp_path / "rehash.db") as conn:
        still_legacy = conn.execute("SELECT password_hash FROM users WHERE user_id = 'legacy_user'").fetchone()[0]
    assert still_legacy == legacy_hash

    # Successful login transparently upgrades the stored hash to the active scheme
    r_ok = client.post("/api/auth/login", json={"user_id": "legacy_user", "password": "MigrateMe123!"})
    assert r_ok.status_code == 200
    assert "access_token" in r_ok.get_json()
    with sqlite3.connect(tmp_path / "rehash.db") as conn:
        upgraded = conn.execute("SELECT password_hash FROM users WHERE user_id = 'legacy_user'").fetchone()[0]
    assert upgraded != legacy_hash
    if get_active_password_hasher() == "argon2id":
        assert upgraded.startswith("$argon2id$")
    else:
        assert upgraded.startswith("pbkdf2_sha256$600000$")
    assert needs_rehash(upgraded) is False

    # Subsequent login succeeds with the upgraded hash
    r_again = client.post("/api/auth/login", json={"user_id": "legacy_user", "password": "MigrateMe123!"})
    assert r_again.status_code == 200


def test_archive_resource_limits_reject_malformed_and_zip_bombs(tmp_path: Path):
    bad = tmp_path / "fake.xlsx"
    bad.write_bytes(b"not a zip archive at all")
    with pytest.raises(ValueError, match="Malformed"):
        validate_archive_resource_limits(bad)

    bomb = tmp_path / "bomb.docx"
    with zipfile.ZipFile(bomb, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("word/document.xml", b"A" * (2 * 1024 * 1024))  # compresses >1000x
    with pytest.raises(ValueError, match="compression ratio|exceeding limit"):
        validate_archive_resource_limits(bomb, max_ratio=50.0)


def test_concurrent_policy_activation_and_rollback(tmp_path: Path):
    from learning.offline_rl import split_decisions_grouped

    svc = FeedbackLearningService(records_db_path=tmp_path / "lr.db", policy_db_path=tmp_path / "lp.db")
    reg = PolicyRegistry(db_path=tmp_path / "reg.db")
    for ver in (1, 2):
        for i in range(4):
            db = svc.record_decision(
                decision_id=f"b_v{ver}_{i}", dataset_version=ver, business_objective="o",
                domain="data_cleaning", context={"context_key": "o"},
                selected_action={"cleaning_strategy": "drop"},
                available_actions=["drop", "keep"], propensity=0.5,
            )
            svc.record_verification_outcome(db.decision_id, passed=False, data_quality_score=0.2, hard_constraint_violated=True)
            dg = svc.record_decision(
                decision_id=f"g_v{ver}_{i}", dataset_version=ver, business_objective="o",
                domain="data_cleaning", context={"context_key": "o"},
                selected_action={"cleaning_strategy": "keep"},
                available_actions=["drop", "keep"], propensity=0.5,
            )
            svc.record_verification_outcome(dg.decision_id, passed=True, data_quality_score=0.95)
    ds = build_historical_decision_dataset(svc.store, domain="data_cleaning")
    train_ds, eval_ds = split_decisions_grouped(ds.decisions, train_ratio=0.5)
    base = CandidatePolicy(version="base", domain="data_cleaning", default_action="drop")
    for ver in ("v1", "v2", "v3"):
        pol = CandidatePolicy(version=ver, domain="data_cleaning", default_action="keep")
        ev = evaluate_policy_offline(pol, base, eval_ds, reward_model_decisions=train_ds)
        reg.register_candidate(pol, ev, actor="trainer", evaluation_decisions=eval_ds)
        reg.approve_policy("data_cleaning", ver, approved_by="admin1", approver_role="admin")

    def _toggle(i: int) -> bool:
        ver = ("v1", "v2", "v3")[i % 3]
        try:
            if i % 2 == 0:
                reg.activate_policy("data_cleaning", ver, actor=f"admin_{i}", approver_role="admin")
            else:
                reg.rollback_policy("data_cleaning", ver, actor=f"admin_{i}", approver_role="admin", reason="race test")
            return True
        except ValueError:
            # Expected when another concurrent thread already made `ver` active
            return False

    with ThreadPoolExecutor(max_workers=6) as pool:
        outcomes = list(pool.map(_toggle, range(12)))

    succeeded = sum(1 for o in outcomes if o)
    assert succeeded >= 1
    with sqlite3.connect(tmp_path / "reg.db") as conn:
        active_rows = conn.execute(
            "SELECT version FROM policy_versions WHERE domain = 'data_cleaning' AND status = 'active'"
        ).fetchall()
    assert len(active_rows) == 1
    audit = reg.get_audit_log("data_cleaning")
    assert sum(1 for a in audit if a["action"] in ("activated", "rollback")) == succeeded


def test_cross_tenant_isolation_datasets_feedback_and_policies(tmp_path: Path, monkeypatch):
    import app as app_module

    monkeypatch.setattr(app_module, "DATASET_DB_PATH", tmp_path / "datasets.db")
    monkeypatch.setattr(app_module, "UPLOAD_DIR", tmp_path / "uploads")
    (tmp_path / "uploads").mkdir(parents=True, exist_ok=True)
    svc = FeedbackLearningService(records_db_path=tmp_path / "t_lr.db", policy_db_path=tmp_path / "t_lp.db")
    reg = PolicyRegistry(db_path=tmp_path / "t_reg.db")
    ctrl = AdaptivePolicyController(feedback_service=svc, policy_registry=reg, mode="shadow")
    monkeypatch.setattr(app_module, "feedback_service", svc)
    monkeypatch.setattr(app_module, "policy_registry", reg)
    monkeypatch.setattr(app_module, "adaptive_controller", ctrl)
    app_module._init_dataset_db()
    app_module._ensure_security_tables()

    client = app_module.app.test_client()
    for uid, role in (("t_alice", "approver"), ("t_bob", "approver")):
        client.post("/api/auth/register", json={"user_id": uid, "password": "StrongPassword123"})
        with sqlite3.connect(tmp_path / "datasets.db") as conn:
            conn.execute("UPDATE users SET role = ? WHERE user_id = ?", (role, uid))
            conn.commit()
    hdr_a = {"Authorization": f"Bearer {client.post('/api/auth/login', json={'user_id': 't_alice', 'password': 'StrongPassword123'}).get_json()['access_token']}"}
    hdr_b = {"Authorization": f"Bearer {client.post('/api/auth/login', json={'user_id': 't_bob', 'password': 'StrongPassword123'}).get_json()['access_token']}"}

    # 1. Dataset upload isolation: Bob cannot analyze Alice's dataset
    csv_bytes = b"unit_id,project_id,availability_status,price,area_sqft\nU1,P1,Available,5000000,1000\n"
    res_up = client.post("/api/upload", headers=hdr_a, data={"file": (io.BytesIO(csv_bytes), "a.csv")}, content_type="multipart/form-data")
    assert res_up.status_code == 200
    ds_id = res_up.get_json()["dataset_id"]
    assert client.post("/api/analyze", headers=hdr_b, json={"question": "Units?", "dataset_id": ds_id}).status_code == 403

    # 2. Malformed .xlsx upload rejected before parsing
    res_bad_xl = client.post("/api/upload", headers=hdr_a, data={"file": (io.BytesIO(b"corrupt"), "bad.xlsx")}, content_type="multipart/form-data")
    assert res_bad_xl.status_code == 400

    # 3. Feedback isolation: Bob cannot submit feedback on Alice's decision
    dec_a = svc.record_decision(dataset_version=1, business_objective="o", domain="data_cleaning", context={}, selected_action={"cleaning_strategy": "keep"}, tenant_id="t_alice")
    assert client.post("/api/feedback/recommendations", headers=hdr_b, json={"decision_id": dec_a.decision_id, "accepted": True}).status_code == 403
    assert client.get("/api/feedback/dataset", headers=hdr_b).get_json()["dataset"] == []

    # 4. Policy isolation: Bob (non-admin approver) cannot inspect Alice's or global policy
    assert client.get("/api/policies/data_cleaning/status?tenant_id=t_alice", headers=hdr_b).status_code == 403
    assert client.get("/api/policies/data_cleaning/status?tenant_id=__global__", headers=hdr_b).status_code == 403
    assert client.get("/api/policies/data_cleaning/status", headers=hdr_a).status_code == 200
