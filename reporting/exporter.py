"""Report generation and CSV export with spreadsheet formula-injection protection."""

import csv
import io
from typing import Any, Dict, List

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_csv_cell(value: Any) -> str:
    """Prefix potentially dangerous formula cells with a single quote."""
    s = "" if value is None else str(value)
    if s.startswith(FORMULA_PREFIXES):
        return f"'{s}"
    return s


def export_records_to_csv(rows: List[Dict[str, Any]], columns: List[str]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([sanitize_csv_cell(c) for c in columns])
    for r in rows:
        writer.writerow([sanitize_csv_cell(r.get(c, "")) for c in columns])
    return buf.getvalue()

