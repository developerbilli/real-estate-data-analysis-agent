"""Phase 13: Autonomous Data Understanding & Unstructured Extraction with Provenance."""

import json
import re
from pathlib import Path
from typing import Any, Dict, Optional
from pydantic import BaseModel, Field

from profiling.normalizers import parse_price_to_inr


class ExtractedProjectRecord(BaseModel):
    project_name: Optional[str] = None
    city: Optional[str] = None
    state: Optional[str] = None
    property_type: Optional[str] = None
    configuration: Optional[str] = None
    starting_price_inr: Optional[float] = None
    total_units: Optional[int] = None
    available_units: Optional[int] = None
    project_status: Optional[str] = None
    expected_completion: Optional[str] = None
    source_file: str
    confidence: float = 0.0
    provenance: Dict[str, str] = Field(default_factory=dict)


def extract_text_from_file(path: Path) -> str:
    """Extract raw text from TXT, JSON, PDF (PyMuPDF), or DOCX (python-docx)."""
    suffix = path.suffix.lower()
    if suffix == ".txt":
        return path.read_text(encoding="utf-8", errors="replace")
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return json.dumps(data, indent=2)
    if suffix == ".pdf":
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise RuntimeError("PyMuPDF (fitz) is required for PDF extraction.") from exc
        with fitz.open(path) as doc:
            return "\n".join(page.get_text() for page in doc)
    if suffix == ".docx":
        try:
            import docx  # python-docx
        except ImportError as exc:
            raise RuntimeError("python-docx is required for DOCX extraction.") from exc
        document = docx.Document(str(path))
        return "\n".join(p.text for p in document.paragraphs)
    raise ValueError(f"Unsupported unstructured format: {suffix}")


def extract_project_entities(text: str, source_file: str = "inline") -> ExtractedProjectRecord:
    """Extract structured real-estate entities with field-level source provenance."""
    provenance: Dict[str, str] = {}
    fields: Dict[str, Any] = {}

    if m := re.search(r"Project:\s*(.+)", text, re.IGNORECASE):
        fields["project_name"] = m.group(1).strip()
        provenance["project_name"] = m.group(0).strip()

    if m := re.search(r"Location:\s*([^,\n]+)(?:,\s*([^\n]+))?", text, re.IGNORECASE):
        fields["city"] = m.group(1).strip()
        provenance["city"] = m.group(0).strip()
        if m.group(2):
            fields["state"] = m.group(2).strip()
            provenance["state"] = m.group(0).strip()

    if m := re.search(r"\b(\d\s*BHK)\b", text, re.IGNORECASE):
        fields["configuration"] = m.group(1).upper().replace(" ", "")
        fields["property_type"] = "Residential"
        provenance["configuration"] = m.group(0).strip()

    if m := re.search(r"starting at\s+([^\n.]+)", text, re.IGNORECASE):
        fields["starting_price_inr"] = parse_price_to_inr(m.group(1).strip())
        provenance["starting_price_inr"] = m.group(0).strip()

    if m := re.search(r"Total units:\s*(\d+)", text, re.IGNORECASE):
        fields["total_units"] = int(m.group(1))
        provenance["total_units"] = m.group(0).strip()

    if m := re.search(r"Available units:\s*(\d+)", text, re.IGNORECASE):
        fields["available_units"] = int(m.group(1))
        provenance["available_units"] = m.group(0).strip()

    if m := re.search(r"Project status:\s*(.+)", text, re.IGNORECASE):
        fields["project_status"] = m.group(1).strip()
        provenance["project_status"] = m.group(0).strip()

    if m := re.search(r"Expected completion:\s*(.+)", text, re.IGNORECASE):
        fields["expected_completion"] = m.group(1).strip().rstrip(".")
        provenance["expected_completion"] = m.group(0).strip()

    confidence = round(min(1.0, len(fields) / 8.0), 2)
    return ExtractedProjectRecord(
        **fields,
        source_file=source_file,
        confidence=confidence,
        provenance=provenance,
    )
