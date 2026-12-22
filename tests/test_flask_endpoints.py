"""Flask endpoint tests: verified JWT auth, server-side dataset_id, ownership, and concurrency."""

import io
from concurrent.futures import ThreadPoolExecutor

from app import app
from hitl.auth import create_jwt_token


def test_flask_upload_ownership_and_jwt_auth():
    client = app.test_client()
    alice_token = create_jwt_token("alice", role="analyst")
    bob_token = create_jwt_token("bob", role="analyst")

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

    # Reject non-CSV upload
    res_bad = client.post(
        "/api/upload",
        headers={"Authorization": f"Bearer {alice_token}"},
        data={"file": (io.BytesIO(b"bad"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert res_bad.status_code == 400

    # Valid CSV upload by alice
    csv_bytes = (
        b"project_id,project_name,property_type,area,price,price_per_sqft,total_units,available_units,sold_units,project_status,possession_date,developer\n"
        b"P1,Test Tower,Residential,Satellite,5000000,5000,10,4,6,Active,2027-01-01,Apex\n"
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
