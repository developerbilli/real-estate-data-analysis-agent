"""Phase 13: Rule-Based Structured Document Extraction with Location Provenance.

Describes itself honestly as rule-based structured extraction (not general-purpose
semantic document understanding). Tracks exact line, JSON path, PDF page, DOCX paragraph,
or DOCX table-cell provenance when extracted via `extract_structured_spans()`.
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


class ExtractedSpan(BaseModel):
    text: str
    location: str  # e.g. line:3 | json:$.project_name | page:2 | paragraph:4 | table:1,row:2,col:1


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
    extraction_method: str = "rule_based_regex"
    # Field-fill completeness (0.0–1.0), NOT calibrated extraction accuracy.
    completeness_score: float = 0.0
    confidence: float = 0.0  # Alias for completeness_score (retained for backward compatibility).
    provenance: Dict[str, str] = Field(default_factory=dict)
    provenance_locations: Dict[str, str] = Field(default_factory=dict)
    warnings: List[str] = Field(default_factory=list)


def _flatten_json_spans(obj: Any, prefix: str = "$") -> List[ExtractedSpan]:
    spans: List[ExtractedSpan] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            spans.extend(_flatten_json_spans(v, f"{prefix}.{k}"))
    elif isinstance(obj, list):
        for i, item in enumerate(obj):
            spans.extend(_flatten_json_spans(item, f"{prefix}[{i}]"))
    elif obj is not None:
        key_name = prefix.rsplit(".", 1)[-1]
        spans.append(ExtractedSpan(text=f"{key_name}: {obj}", location=f"json:{prefix}"))
    return spans


def extract_structured_spans(path: Path, use_ocr: bool = False) -> tuple:
    """Extract location-tagged spans from TXT, JSON, PDF (PyMuPDF + optional OCR), or DOCX (paragraphs + tables).

    Returns (spans: List[ExtractedSpan], warnings: List[str]).
    """
    if not path.exists():
        raise FileNotFoundError(f"File not found: {path}")
    if path.stat().st_size > MAX_UNSTRUCTURED_FILE_BYTES:
        raise ValueError(f"File exceeds {MAX_UNSTRUCTURED_FILE_BYTES // (1024 * 1024)} MB limit.")

    warnings: List[str] = []
    suffix = path.suffix.lower()
    if suffix == ".txt":
        raw = path.read_text(encoding="utf-8", errors="replace")
        spans = [
            ExtractedSpan(text=line, location=f"line:{idx}")
            for idx, line in enumerate(raw.splitlines(), start=1)
            if line.strip()
        ]
        return spans, warnings

    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return _flatten_json_spans(data), warnings

    if suffix == ".pdf":
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise RuntimeError("PyMuPDF (fitz) is required for PDF extraction.") from exc
        spans = []
        with fitz.open(path) as doc:
            if len(doc) > MAX_PDF_PAGES:
                raise ValueError(f"PDF exceeds maximum page limit ({MAX_PDF_PAGES}).")
            for p_idx, page in enumerate(doc, start=1):
                txt = (page.get_text() or "").strip()
                if txt:
                    for l_idx, line in enumerate(txt.splitlines(), start=1):
                        if line.strip():
                            spans.append(ExtractedSpan(text=line, location=f"page:{p_idx},line:{l_idx}"))
                elif use_ocr:
                    try:
                        import pytesseract
                        from PIL import Image
                        import io

                        pix = page.get_pixmap()
                        img = Image.open(io.BytesIO(pix.tobytes("png")))
                        ocr_txt = pytesseract.image_to_string(img)
                        for l_idx, line in enumerate(ocr_txt.splitlines(), start=1):
                            if line.strip():
                                spans.append(ExtractedSpan(text=line, location=f"page:{p_idx},ocr_line:{l_idx}"))
                    except ImportError:
                        warnings.append(f"Scanned PDF page {p_idx} detected; install pytesseract and Pillow for OCR.")
                else:
                    warnings.append(f"PDF page {p_idx} contains no selectable text; OCR is disabled (use_ocr=False).")
        return spans, warnings

    if suffix == ".docx":
        from hitl.security import validate_archive_resource_limits
        validate_archive_resource_limits(path)
        try:
            import docx  # python-docx
        except ImportError as exc:
            raise RuntimeError("python-docx is required for DOCX extraction.") from exc
        document = docx.Document(str(path))
        spans = []
        for p_idx, para in enumerate(document.paragraphs, start=1):
            if para.text.strip():
                spans.append(ExtractedSpan(text=para.text.strip(), location=f"paragraph:{p_idx}"))
        for t_idx, table in enumerate(document.tables, start=1):
            for r_idx, row in enumerate(table.rows, start=1):
                row_text = " | ".join(cell.text.strip() for cell in row.cells)
                if row_text.strip(" |"):
                    spans.append(ExtractedSpan(text=row_text, location=f"table:{t_idx},row:{r_idx}"))
                for c_idx, cell in enumerate(row.cells, start=1):
                    if cell.text.strip():
                        spans.append(
                            ExtractedSpan(
                                text=cell.text.strip(),
                                location=f"table:{t_idx},row:{r_idx},col:{c_idx}",
                            )
                        )
        return spans, warnings

    raise ValueError(f"Unsupported unstructured format: {suffix}")


def extract_text_from_file(path: Path) -> str:
    """Extract raw text from TXT, JSON, PDF (PyMuPDF), or DOCX (python-docx, including tables)."""
    if path.suffix.lower() == ".json":
        if not path.exists():
            raise FileNotFoundError(f"File not found: {path}")
        if path.stat().st_size > MAX_UNSTRUCTURED_FILE_BYTES:
            raise ValueError(f"File exceeds {MAX_UNSTRUCTURED_FILE_BYTES // (1024 * 1024)} MB limit.")
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
        return json.dumps(data, indent=2)
    spans, _warnings = extract_structured_spans(path)
    # Avoid duplicating individual DOCX cell text already included in row text
    return "\n".join(s.text for s in spans if ",col:" not in s.location)


def _find_location(spans: Optional[List[ExtractedSpan]], snippet: str) -> Optional[str]:
    if not spans or not snippet:
        return None
    needle = snippet.strip().lower()
    for sp in spans:
        if needle in sp.text.lower():
            return sp.location
    return None


def extract_project_entities(
    text: str,
    source_file: str = "inline",
    spans: Optional[List[ExtractedSpan]] = None,
    extra_warnings: Optional[List[str]] = None,
) -> ExtractedProjectRecord:
    """Extract structured real-estate entities using rule-based patterns with snippet & location provenance."""
    provenance: Dict[str, str] = {}
    provenance_locations: Dict[str, str] = {}
    fields: Dict[str, Any] = {}
    warnings: List[str] = list(extra_warnings or [])

    if spans is None:
        spans = [
            ExtractedSpan(text=line, location=f"line:{idx}")
            for idx, line in enumerate(text.splitlines(), start=1)
            if line.strip()
        ]

    def _record_prov(field_name: str, matched: str) -> None:
        provenance[field_name] = matched
        loc = _find_location(spans, matched)
        if loc:
            provenance_locations[field_name] = loc

    if m := re.search(r"Project:\s*(.+)", text, re.IGNORECASE):
        fields["project_name"] = m.group(1).strip()
        _record_prov("project_name", m.group(0).strip())

    if m := re.search(r"Location:\s*([^,\n]+)(?:,\s*([^\n]+))?", text, re.IGNORECASE):
        fields["city"] = m.group(1).strip()
        _record_prov("city", m.group(0).strip())
        if m.group(2):
            fields["state"] = m.group(2).strip()
            _record_prov("state", m.group(0).strip())

    bhk_matches = re.findall(r"\b(\d\s*BHK)\b", text, re.IGNORECASE)
    if bhk_matches:
        unique_configs = sorted({c.upper().replace(" ", "") for c in bhk_matches})
        fields["configuration"] = ", ".join(unique_configs)
        _record_prov("configuration", unique_configs[0])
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
                _record_prov("starting_price_inr", m.group(0).strip())
            else:
                warnings.append(f"Could not parse valid positive INR price from '{raw_price}'.")

    if m := re.search(r"Total units:\s*(-?\d+)", text, re.IGNORECASE):
        val = int(m.group(1))
        if val >= 0:
            fields["total_units"] = val
            _record_prov("total_units", m.group(0).strip())
        else:
            warnings.append(f"Negative total_units ({val}) ignored.")

    if m := re.search(r"Available units:\s*(-?\d+)", text, re.IGNORECASE):
        val = int(m.group(1))
        if val >= 0:
            fields["available_units"] = val
            _record_prov("available_units", m.group(0).strip())
        else:
            warnings.append(f"Negative available_units ({val}) ignored.")

    if "available_units" in fields and "total_units" in fields and fields["available_units"] > fields["total_units"]:
        warnings.append(
            f"Inconsistent inventory: available_units ({fields['available_units']}) > total_units ({fields['total_units']})."
        )

    if m := re.search(r"Project status:\s*(.+)", text, re.IGNORECASE):
        fields["project_status"] = m.group(1).strip()
        _record_prov("project_status", m.group(0).strip())

    if m := re.search(r"Expected completion:\s*(.+)", text, re.IGNORECASE):
        fields["expected_completion"] = m.group(1).strip().rstrip(".")
        _record_prov("expected_completion", m.group(0).strip())

    completeness = round(min(1.0, len(fields) / 10.0), 2)
    return ExtractedProjectRecord(
        **fields,
        source_file=source_file,
        extraction_method="rule_based_regex",
        completeness_score=completeness,
        confidence=completeness,
        provenance=provenance,
        provenance_locations=provenance_locations,
        warnings=warnings,
    )


def extract_project_from_file(path: Path, use_ocr: bool = False) -> ExtractedProjectRecord:
    """Convenience helper preserving exact file location provenance and extraction warnings."""
    spans, warn = extract_structured_spans(path, use_ocr=use_ocr)
    text = "\n".join(s.text for s in spans if ",col:" not in s.location)
    return extract_project_entities(text, source_file=path.name, spans=spans, extra_warnings=warn)


def assess_review_requirements(record: ExtractedProjectRecord) -> List[str]:
    """Identify missing key fields, extraction warnings, or low completeness requiring human review."""
    review_fields: List[str] = []
    for required_field in ("project_name", "city", "starting_price_inr", "total_units", "available_units"):
        if getattr(record, required_field) is None:
            review_fields.append(required_field)
    if record.warnings:
        review_fields.append("extraction_warnings")
    if record.completeness_score < 0.7:
        review_fields.append("low_completeness")
    return review_fields


def write_structured_project_csv(
    record: ExtractedProjectRecord,
    output_path: Path,
    project_id: str,
) -> Dict[str, Any]:
    """Convert an ExtractedProjectRecord into a formula-safe structured project-level CSV dataset."""
    import csv
    from reporting.exporter import sanitize_csv_cell

    review_fields = assess_review_requirements(record)
    needs_review = bool(review_fields)
    columns = [
        "project_id",
        "project_name",
        "city",
        "state",
        "property_type",
        "configuration",
        "starting_price_inr",
        "total_units",
        "available_units",
        "project_status",
        "expected_completion",
        "source_file",
        "extraction_method",
        "completeness_score",
        "needs_human_review",
        "review_fields",
        "provenance_json",
        "provenance_locations_json",
    ]
    row = {
        "project_id": project_id,
        "project_name": record.project_name or "",
        "city": record.city or "",
        "state": record.state or "",
        "property_type": record.property_type or "",
        "configuration": record.configuration or "",
        "starting_price_inr": "" if record.starting_price_inr is None else record.starting_price_inr,
        "total_units": "" if record.total_units is None else record.total_units,
        "available_units": "" if record.available_units is None else record.available_units,
        "project_status": record.project_status or "",
        "expected_completion": record.expected_completion or "",
        "source_file": record.source_file,
        "extraction_method": record.extraction_method,
        "completeness_score": record.completeness_score,
        "needs_human_review": "true" if needs_review else "false",
        "review_fields": ";".join(review_fields),
        "provenance_json": json.dumps(record.provenance, sort_keys=True),
        "provenance_locations_json": json.dumps(record.provenance_locations, sort_keys=True),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=columns)
        writer.writeheader()
        writer.writerow({k: sanitize_csv_cell(v) for k, v in row.items()})

    return {
        "path": str(output_path),
        "needs_human_review": needs_review,
        "review_fields": review_fields,
        "row": row,
    }
