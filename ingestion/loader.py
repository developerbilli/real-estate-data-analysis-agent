"""Reusable DatasetLoader supporting CSV and Excel with validation."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

ALLOWED_EXTENSIONS = {".csv", ".xlsx"}
MAX_FILE_SIZE_BYTES = 50 * 1024 * 1024  # 50 MB
MAX_EXCEL_ROWS = 200_000
MAX_CSV_ROWS = 200_000
MAX_EXCEL_COLS = 100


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
            rows = []
            for idx, r in enumerate(reader, start=1):
                if idx > MAX_CSV_ROWS:
                    raise DatasetLoadError(f"CSV file exceeds {MAX_CSV_ROWS} rows limit.")
                rows.append(r)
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
        if fmt != "xlsx":
            raise DatasetLoadError(f"Expected .xlsx file, got '{fmt}'")
        try:
            import openpyxl
        except ImportError as exc:
            raise DatasetLoadError("openpyxl is required to load Excel files.") from exc

        wb = openpyxl.load_workbook(file_path, read_only=True, data_only=True)
        target_sheet = sheet_name or wb.sheetnames[0]
        if target_sheet not in wb.sheetnames:
            raise DatasetLoadError(f"Sheet '{target_sheet}' not found. Available: {wb.sheetnames}")
        ws = wb[target_sheet]

        row_iter = ws.iter_rows(values_only=True)
        try:
            header_row = next(row_iter)
        except StopIteration:
            raise DatasetLoadError(f"Excel sheet '{target_sheet}' is empty.")

        columns = [str(c).strip() if c is not None else "" for c in header_row]
        if len(columns) > MAX_EXCEL_COLS:
            raise DatasetLoadError(f"Excel sheet exceeds {MAX_EXCEL_COLS} columns limit.")
        if any(not c for c in columns):
            raise DatasetLoadError("Excel sheet contains blank header column(s).")
        if len(set(columns)) != len(columns):
            raise DatasetLoadError("Excel sheet contains duplicate header column(s).")

        rows: List[Dict[str, Any]] = []
        for idx, r in enumerate(row_iter, start=1):
            if idx > MAX_EXCEL_ROWS:
                raise DatasetLoadError(f"Excel sheet exceeds {MAX_EXCEL_ROWS} rows limit.")
            rows.append(dict(zip(columns, r)))

        if not rows:
            raise DatasetLoadError(f"Excel sheet '{target_sheet}' has no data rows.")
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

