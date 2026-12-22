"""Phase 13: Pattern-Based Unstructured Document Extraction with Provenance & Safety Guards.

Note: `extract_project_entities` uses structured regex patterns for common real-estate
brochure/summary layouts — it is not general-purpose LLM/NLP document understanding.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field

from profiling.normalizers import parse_price_to_inr

MAX_UNSTRUCTURED_FILE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_PDF_PAGES = 100
_NON_INR_CURRENCY = re.compile(r"(\$|€|£|\bUSD\b|\bEUR\b|\bGBP\b)", re.IGNORECASE)
_STARTING_PRICE_RE = re.compile(
    r"starting at\s+((?:₹|Rs\.?|\$|€|£|\bUSD\b|\bEUR\b|\bGBP\b)?\s*\d[\d,]*(?:\.\d+)?\s*(?:crores?|cr\.?|lakhs?|lac|l)?)",
    re.IGNORECASE,
)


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
    # Measures field-fill completeness (0.0–1.0), NOT extraction accuracy.
    confidence: float = 0.0
    provenance: Dict[str, str] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


def extract_text_from_file(path: Path) -> str:
    """Extract raw text from TXT, JSON, PDF (PyMuPDF), or DOCX (python-docx, including tables)."""
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.stat().st_size > MAX_UNSTRUCTURED_FILE_BYTES:
        raise ValueError(f"File exceeds {MAX_UNSTRUCTURED_FILE_BYTES // (1024 * 1024)} MB limit.")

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
            if len(doc) > MAX_PDF_PAGES:
                raise ValueError(f"PDF exceeds maximum page limit ({MAX_PDF_PAGES}).")
            return "\n".join(page.get_text() for page in doc)
    if suffix == ".docx":
        try:
            import docx  # python-docx
        except ImportError as exc:
            raise RuntimeError("python-docx is required for DOCX extraction.") from exc
        document = docx.Document(str(path))
        parts = [p.text for p in document.paragraphs if p.text.strip()]
        for table in document.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip(" |"):
                    parts.append(row_text)
        return "\n".join(parts)
    raise ValueError(f"Unsupported unstructured format: {suffix}")


def extract_project_entities(text: str, source_file: str = "inline") -> ExtractedProjectRecord:
    """Extract structured real-estate entities using explicit patterns with provenance and validation warnings."""
    provenance: Dict[str, str] = {}
    fields: Dict[str, Any] = {}
    warnings: List[str] = []

    if m := re.search(r"Project:\s*(.+)", text, re.IGNORECASE):
        fields["project_name"] = m.group(1).strip()
        provenance["project_name"] = m.group(0).strip()

    if m := re.search(r"Location:\s*([^,\n]+)(?:,\s*([^\n]+))?", text, re.IGNORECASE):
        fields["city"] = m.group(1).strip()
        provenance["city"] = m.group(0).strip()
        if m.group(2):
            fields["state"] = m.group(2).strip()
            provenance["state"] = m.group(0).strip()

    bhk_matches = re.findall(r"\b(\d\s*BHK)\b", text, re.IGNORECASE)
    if bhk_matches:
        unique_configs = sorted({c.upper().replace(" ", "") for c in bhk_matches})
        fields["configuration"] = ", ".join(unique_configs)
        provenance["configuration"] = f"Matched: {fields['configuration']}"
        if not re.search(r"\b(commercial|office|retail|mixed[- ]use)\b", text, re.IGNORECASE):
            fields["property_type"] = "Residential"

    if m := _STARTING_PRICE_RE.search(text):
        raw_price = m.group(1).strip()
        if _NON_INR_CURRENCY.search(raw_price):
            warnings.append(f"Non-INR currency detected in starting price '{raw_price}'; skipped INR conversion.")
        else:
            parsed = parse_price_to_inr(raw_price)
            if parsed is not None and parsed > 0:
                fields["starting_price_inr"] = parsed
                provenance["starting_price_inr"] = m.group(0).strip()
            else:
                warnings.append(f"Could not parse valid positive INR price from '{raw_price}'.")

    if m := re.search(r"Total units:\s*(-?\d+)", text, re.IGNORECASE):
        val = int(m.group(1))
        if val >= 0:
            fields["total_units"] = val
            provenance["total_units"] = m.group(0).strip()
        else:
            warnings.append(f"Negative total_units ({val}) ignored.")

    if m := re.search(r"Available units:\s*(-?\d+)", text, re.IGNORECASE):
        val = int(m.group(1))
        if val >= 0:
            fields["available_units"] = val
            provenance["available_units"] = m.group(0).strip()
        else:
            warnings.append(f"Negative available_units ({val}) ignored.")

    if "available_units" in fields and "total_units" in fields and fields["available_units"] > fields["total_units"]:
        warnings.append(
            f"Inconsistent inventory: available_units ({fields['available_units']}) > total_units ({fields['total_units']})."
        )

    if m := re.search(r"Project status:\s*(.+)", text, re.IGNORECASE):
        fields["project_status"] = m.group(1).strip()
        provenance["project_status"] = m.group(0).strip()

    if m := re.search(r"Expected completion:\s*(.+)", text, re.IGNORECASE):
        fields["expected_completion"] = m.group(1).strip().rstrip(".")
        provenance["expected_completion"] = m.group(0).strip()

    completeness = round(min(1.0, len(fields) / 10.0), 2)
    return ExtractedProjectRecord(
        **fields,
        source_file=source_file,
        confidence=completeness,
        provenance=provenance,
        warnings=warnings,
    )
