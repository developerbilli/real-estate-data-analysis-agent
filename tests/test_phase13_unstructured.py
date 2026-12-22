"""Tests for Phase 13 Autonomous Data Understanding & Unstructured Extraction."""

from pathlib import Path
from data_prep.unstructured_extractor import extract_project_entities, extract_text_from_file


def test_phase13_extract_project_entities_with_provenance(tmp_path: Path):
    doc = tmp_path / "brochure.txt"
    doc.write_text(
        "Project: Green Valley Residency\n"
        "Location: Ahmedabad, Gujarat\n"
        "2BHK apartments starting at 85 lakh.\n"
        "Total units: 240\n"
        "Available units: 64\n"
        "Project status: Under Construction\n"
        "Expected completion: December 2028.\n",
        encoding="utf-8",
    )
    text = extract_text_from_file(doc)
    rec = extract_project_entities(text, source_file=doc.name)

    assert rec.project_name == "Green Valley Residency"
    assert rec.city == "Ahmedabad"
    assert rec.state == "Gujarat"
    assert rec.property_type == "Residential"
    assert rec.configuration == "2BHK"
    assert rec.starting_price_inr == 8_500_000.0
    assert rec.total_units == 240
    assert rec.available_units == 64
    assert rec.project_status == "Under Construction"
    assert rec.expected_completion == "December 2028"
    assert rec.confidence >= 0.9
    assert "project_name" in rec.provenance
    assert "starting_price_inr" in rec.provenance
