"""Reusable DatasetLoader supporting CSV and Excel with validation."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ALLOWED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB


class DatasetLoadError(Exception):
    """Raised when a dataset fails format, size, encoding, or content validation."""


@dataclass
class StandardizedDataset:
    columns: List[str]
    rows: List[Dict[str, Any]]
    file_format: str
    encoding: str
    sheet_name: Optional[str] = None


class DatasetLoader:
    """Loads CSV and Excel files into a standardized representation."""

    def detect_format(self, file_path: Path) -> str:
        ext = file_path.suffix.lower()
        if ext not in ALLOWED_EXTENSIONS:
            raise DatasetLoadError(f"Unsupported file extension '{ext}'. Allowed: {sorted(ALLOWED_EXTENSIONS)}")
        return ext.lstrip(".")

    def _validate_file(self, file_path: Path) -> str:
        if not file_path.exists() or not file_path.is_file():
            raise DatasetLoadError(f"File not found: {file_path}")
        size = file_path.stat().st_size
        if size == 0:
            raise DatasetLoadError(f"File is empty: {file_path}")
        if size > MAX_FILE_SIZE_BYTES:
            raise DatasetLoadError(f"File exceeds {MAX_FILE_SIZE_BYTES} bytes limit.")
        return self.detect_format(file_path)

    def _detect_encoding(self, file_path: Path) -> str:
        raw = file_path.read_bytes()[:4096]
        for enc in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                raw.decode(enc)
                return enc
            except UnicodeDecodeError:
                continue
        raise DatasetLoadError(f"Unable to detect supported encoding for {file_path}")

    def load_csv(self, file_path: Path) -> StandardizedDataset:
        fmt = self._validate_file(file_path)
        if fmt != "csv":
            raise DatasetLoadError(f"Expected CSV file, got '{fmt}'")
        enc = self._detect_encoding(file_path)
        with file_path.open("r", encoding=enc, newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames:
                raise DatasetLoadError(f"CSV file has no header row: {file_path}")
            rows = list(reader)
            if not rows:
                raise DatasetLoadError(f"CSV file has no data rows: {file_path}")
        return StandardizedDataset(
            columns=list(reader.fieldnames),
            rows=rows,
            file_format="csv",
            encoding=enc,
        )

    def load_excel(self, file_path: Path, sheet_name: Optional[str] = None) -> StandardizedDataset:
        fmt = self._validate_file(file_path)
        if fmt not in ("xlsx", "xls"):
            raise DatasetLoadError(f"Expected Excel file, got '{fmt}'")
        try:
            import openpyxl
        except ImportError as exc:
            raise DatasetLoadError("openpyxl is required to load Excel files.") from exc

        wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
        target_sheet = sheet_name or wb.sheetnames[0]
        if target_sheet not in wb.sheetnames:
            raise DatasetLoadError(f"Sheet '{target_sheet}' not found. Available: {wb.sheetnames}")
        ws = wb[target_sheet]
        iter_rows = list(ws.iter_rows(values_only=True))
        if not iter_rows or len(iter_rows) < 2:
            raise DatasetLoadError(f"Excel sheet '{target_sheet}' is empty or missing data rows.")
        columns = [str(c).strip() for c in iter_rows[0]]
        rows = [dict(zip(columns, r)) for r in iter_rows[1:]]
        return StandardizedDataset(
            columns=columns,
            rows=rows,
            file_format=fmt,
            encoding="binary",
            sheet_name=target_sheet,
        )

    def load(self, file_path: Path, sheet_name: Optional[str] = None) -> StandardizedDataset:
        fmt = self.detect_format(file_path)
        if fmt == "csv":
            return self.load_csv(file_path)
        return self.load_excel(file_path, sheet_name=sheet_name)

