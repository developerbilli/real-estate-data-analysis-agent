"""Flask endpoint tests: file upload, analysis, and concurrent requests."""

import io
from concurrent.futures import ThreadPoolExecutor

from app import app


def test_flask_upload_and_analyze():
    client = app.test_client()

    # Reject non-CSV upload
    res_bad = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(b"bad"), "notes.txt")},
        content_type="multipart/form-data",
    )
    assert res_bad.status_code == 400

    # Valid CSV upload
    csv_bytes = (
        b"project_id,project_name,property_type,area,price,price_per_sqft,total_units,available_units,sold_units,project_status,possession_date,developer\n"
        b"P1,Test Tower,Residential,Satellite,5000000,5000,10,4,6,Active,2027-01-01,Apex\n"
    )
    res_up = client.post(
        "/api/upload",
        data={"file": (io.BytesIO(csv_bytes), "test_upload.csv")},
        content_type="multipart/form-data",
    )
    assert res_up.status_code == 200
    ds_path = res_up.get_json()["dataset_path"]

    # Analyze uploaded dataset
    res_an = client.post("/api/analyze", json={"question": "How many residential projects?", "dataset_path": ds_path})
    assert res_an.status_code == 200
    assert res_an.get_json()["verification"]["passed"] is True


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

