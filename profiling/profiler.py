"""Schema detection and statistical profiling for real estate datasets."""

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from statistics import mean, median, stdev
from typing import Any, Dict, List

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
SENSITIVE_HINTS = ("email", "phone", "mobile", "ssn", "pan", "aadhaar", "owner_name")


@dataclass
class ColumnProfile:
    name: str
    inferred_type: str  # Numerical, Categorical, Date, Identifier, Boolean
    sensitive: bool
    missing_pct: float
    unique_count: int
    stats: Dict[str, Any] = field(default_factory=dict)


class SchemaProfiler:
    """Detects column types and computes statistical profiles."""

    def infer_column_type(self, col_name: str, values: List[str]) -> str:
        lower = col_name.lower()
        if lower.endswith("_id") or lower == "id":
            return "Identifier"
        non_empty = [v.strip() for v in values if v is not None and str(v).strip() != ""]
        if not non_empty:
            return "Categorical"
        if all(str(v).lower() in ("true", "false", "0", "1", "yes", "no") for v in non_empty):
            return "Boolean"
        if all(DATE_RE.match(str(v)) for v in non_empty):
            return "Date"
        try:
            [float(v) for v in non_empty]
            return "Numerical"
        except ValueError:
            return "Categorical"

    def profile(self, columns: List[str], rows: List[Dict[str, Any]]) -> List[ColumnProfile]:
        total = len(rows)
        profiles: List[ColumnProfile] = []

        for col in columns:
            raw_vals = [str(r.get(col, "")).strip() if r.get(col) is not None else "" for r in rows]
            non_empty = [v for v in raw_vals if v != ""]
            missing_pct = round(((total - len(non_empty)) / total) * 100, 2) if total else 0.0
            ctype = self.infer_column_type(col, raw_vals)
            sensitive = any(h in col.lower() for h in SENSITIVE_HINTS)

            stats: Dict[str, Any] = {}
            if ctype == "Numerical" and non_empty:
                nums = sorted(float(v) for v in non_empty)
                n = len(nums)
                q1 = nums[n // 4]
                q3 = nums[(3 * n) // 4]
                stats = {
                    "mean": round(mean(nums), 2),
                    "median": round(median(nums), 2),
                    "min": nums[0],
                    "max": nums[-1],
                    "std": round(stdev(nums), 2) if n > 1 else 0.0,
                    "q1": q1,
                    "q3": q3,
                }
            elif ctype in ("Categorical", "Boolean") and non_empty:
                dist = Counter(non_empty)
                stats = {"distribution": dict(dist.most_common(10))}

            profiles.append(
                ColumnProfile(
                    name=col,
                    inferred_type=ctype,
                    sensitive=sensitive,
                    missing_pct=missing_pct,
                    unique_count=len(set(non_empty)),
                    stats=stats,
                )
            )
        return profiles

