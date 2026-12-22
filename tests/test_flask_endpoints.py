"""Flask endpoint tests: server-side dataset_id, ownership isolation, and concurrency."""

import io
from concurrent.futures import ThreadPoolExecutor

from app import app


def test_flask_upload_ownership_and_path_rejection():
    client = app.test_client()

    # Reject arbitrary dataset_path
    res_path = client.post("/api/analyze", json={"question": "Test", "dataset_path": "/etc/passwd"})
    assert res_path.status_code == 400

    # Reject non-CSV upload
    res_bad = client.post(
        "/api/upload",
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
        headers={"X-User-Id": "alice"},
        data={"file": (io.BytesIO(csv_bytes), "test_upload.csv")},
        content_type="multipart/form-data",
    )
    assert res_up.status_code == 200
    body = res_up.get_json()
    assert "dataset_id" in body and "dataset_path" not in body
    ds_id = body["dataset_id"]

    # Bob cannot access Alice's dataset
    res_bob = client.post(
        "/api/analyze",
        headers={"X-User-Id": "bob"},
        json={"question": "How many residential projects?", "dataset_id": ds_id},
    )
    assert res_bob.status_code == 403

    # Alice can analyze her own dataset
    res_alice = client.post(
        "/api/analyze",
        headers={"X-User-Id": "alice"},
        json={"question": "How many residential projects?", "dataset_id": ds_id},
    )
    assert res_alice.status_code == 200
    assert res_alice.get_json()["verification"]["passed"] is True


def test_concurrent_flask_analyze_requests():
    def _call(q: str) -> int:
        c = app.test_client()
        r = c.post("/api/analyze", json={"question": q})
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
