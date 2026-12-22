"""Flask endpoint tests: verified JWT auth, server-side dataset_id, ownership, and concurrency."""

import io
from concurrent.futures import ThreadPoolExecutor

from app import app
from hitl.auth import create_jwt_token


def test_flask_upload_ownership_and_jwt_auth():
    client = app.test_client()
    client.post("/api/auth/register", json={"user_id": "alice", "password": "AlicePassword123"})
    client.post("/api/auth/register", json={"user_id": "bob", "password": "BobPassword123"})
    alice_token = create_jwt_token("alice", role="analyst")
    bob_token = create_jwt_token("bob", role="analyst")

    # Unregistered user with valid JWT is rejected (401)
    ghost_token = create_jwt_token("ghost_user", role="admin")
    res_ghost = client.post("/api/analyze", headers={"Authorization": f"Bearer {ghost_token}"}, json={"question": "Test"})
    assert res_ghost.status_code == 401

    # Unauthenticated or X-User-Id spoofing without JWT is rejected (401)
    res_unauth = client.post("/api/analyze", headers={"X-User-Id": "alice"}, json={"question": "Test"})
    assert res_unauth.status_code == 401

    # Reject arbitrary dataset_path even with valid JWT
    res_path = client.post(
        "/api/analyze",
        headers={"Authorization": f"Bearer {alice_token}"},
        json={"question": "Test", "dataset_path": "/etc/passwd"},
    )
    assert res_path.status_code == 400

    # Reject unsupported executable upload
    res_bad = client.post(
        "/api/upload",
        headers={"Authorization": f"Bearer {alice_token}"},
        data={"file": (io.BytesIO(b"MZ"), "malware.exe")},
        content_type="multipart/form-data",
    )
    assert res_bad.status_code == 400

    # Supported unstructured .txt upload returns extracted record
    res_txt = client.post(
        "/api/upload",
        headers={"Authorization": f"Bearer {alice_token}"},
        data={"file": (io.BytesIO(b"Project: Green Valley\nLocation: Ahmedabad, Gujarat\nTotal units: 40\n"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert res_txt.status_code == 200
    txt_body = res_txt.get_json()
    assert txt_body["kind"] == "unstructured_document"
    assert txt_body["extracted_record"]["project_name"] == "Green Valley"
    assert txt_body["extracted_record"]["total_units"] == 40

    # Valid CSV upload by alice (unit-level schema)
    csv_bytes = (
        b"unit_id,project_id,availability_status,price,area_sqft\n"
        b"U1,P1,Available,5000000,1000\n"
    )
    res_up = client.post(
        "/api/upload",
        headers={"Authorization": f"Bearer {alice_token}"},
        data={"file": (io.BytesIO(csv_bytes), "test_upload.csv")},
        content_type="multipart/form-data",
    )
    assert res_up.status_code == 200
    ds_id = res_up.get_json()["dataset_id"]

    # Bob cannot access Alice's dataset
    res_bob = client.post(
        "/api/analyze",
        headers={"Authorization": f"Bearer {bob_token}"},
        json={"question": "How many residential projects?", "dataset_id": ds_id},
    )
    assert res_bob.status_code == 403

    # Alice can analyze her own dataset
    res_alice = client.post(
        "/api/analyze",
        headers={"Authorization": f"Bearer {alice_token}"},
        json={"question": "How many residential projects?", "dataset_id": ds_id},
    )
    assert res_alice.status_code == 200
    assert res_alice.get_json()["verification"]["passed"] is True


def test_concurrent_flask_analyze_requests():
    app.test_client().post("/api/auth/register", json={"user_id": "alice", "password": "AlicePassword123"})
    token = create_jwt_token("alice", role="analyst")

    def _call(q: str) -> int:
        c = app.test_client()
        r = c.post("/api/analyze", headers={"Authorization": f"Bearer {token}"}, json={"question": q})
        return r.status_code

    questions = [
        "How many residential projects?",
        "Which areas have the highest property prices?",
        "Compare residential and commercial properties.",
        "Show me properties available under ₹50 lakh.",
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        statuses = list(pool.map(_call, questions))
    assert all(s == 200 for s in statuses)


def test_app_managed_register_and_login():
    client = app.test_client()
    r_reg = client.post("/api/auth/register", json={"user_id": "charlie_sec", "password": "StrongPassword123"})
    assert r_reg.status_code in (201, 409)

    r_bad = client.post("/api/auth/login", json={"user_id": "charlie_sec", "password": "wrong"})
    assert r_bad.status_code == 401

    r_ok = client.post("/api/auth/login", json={"user_id": "charlie_sec", "password": "StrongPassword123"})
    assert r_ok.status_code == 200
    token = r_ok.get_json()["access_token"]

    r_up = client.post(
        "/api/upload",
        headers={"Authorization": f"Bearer {token}"},
        data={"file": (io.BytesIO(b"unit_id,project_id,availability_status,price,area_sqft\nU1,P1,Available,5000000,1000\n"), "u.csv")},
        content_type="multipart/form-data",
    )
    assert r_up.status_code == 200
    ds_id = r_up.get_json()["dataset_id"]

    r_an = client.post(
        "/api/analyze",
        headers={"Authorization": f"Bearer {token}"},
        json={"question": "How many residential projects?", "dataset_id": ds_id},
    )
    assert r_an.status_code == 200

    # Another analyst cannot retrieve charlie_sec's approval
    client.post("/api/auth/register", json={"user_id": "dave_sec", "password": "StrongPassword123"})
    dave_token = client.post("/api/auth/login", json={"user_id": "dave_sec", "password": "StrongPassword123"}).get_json()["access_token"]
    import uuid
    from app import workflow_graph
    from hitl.approval_manager import ApprovalRequest
    app_id = f"app_charlie_{uuid.uuid4().hex[:6]}"
    workflow_graph.approval_manager.create_request(
        ApprovalRequest(
            approval_id=app_id,
            action="final_report_publication",
            reason="Test",
            impact="High",
            dataset_id=ds_id,
            dataset_version=1,
            request_id="req_c1",
            requested_by="charlie_sec",
        )
    )
    r_get_dave = client.get(f"/api/approvals/{app_id}", headers={"Authorization": f"Bearer {dave_token}"})
    assert r_get_dave.status_code == 403


def test_logout_revokes_jwt_token():
    client = app.test_client()
    client.post("/api/auth/register", json={"user_id": "logout_user", "password": "LogoutPass123"})
    res_login = client.post("/api/auth/login", json={"user_id": "logout_user", "password": "LogoutPass123"})
    token = res_login.get_json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    # Token works before logout
    res_before = client.post("/api/analyze", headers=headers, json={"question": "How many units?"})
    assert res_before.status_code == 200

    # Logout revokes token
    res_out = client.post("/api/auth/logout", headers=headers)
    assert res_out.status_code == 200

    # Same token is rejected with 401 after logout
    res_after = client.post("/api/analyze", headers=headers, json={"question": "How many units?"})
    assert res_after.status_code == 401


def test_separation_of_duties_http_endpoint():
    import sqlite3
    from app import DATASET_DB_PATH
    client = app.test_client()
    client.post("/api/auth/register", json={"user_id": "sod_admin", "password": "SodPassword123"})
    with sqlite3.connect(DATASET_DB_PATH) as conn:
        conn.execute("UPDATE users SET role = 'admin' WHERE user_id = 'sod_admin'")
        conn.commit()
    token = client.post("/api/auth/login", json={"user_id": "sod_admin", "password": "SodPassword123"}).get_json()["access_token"]
    headers = {"Authorization": f"Bearer {token}"}

    res_an = client.post("/api/analyze", headers=headers, json={"question": "Check inventory"})
    assert res_an.status_code == 200
    app_id = res_an.get_json()["pending_approval_id"]
    assert app_id

    # Same user who requested the analysis cannot approve their own request
    res_dec = client.post(f"/api/approvals/{app_id}/decide", headers=headers, json={"decision": "approved"})
    assert res_dec.status_code == 403
