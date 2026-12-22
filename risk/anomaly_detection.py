"""Statistical anomaly detection (Z-score, IQR, and time-series) with explicit limitations."""

from dataclasses import dataclass
from statistics import mean, stdev
from typing import List


@dataclass
class StatisticalOutlier:
    index: int
    value: float
    method: str
    score: float
    limitation_note: str


def detect_zscore_outliers(values: List[float], threshold: float = 2.5) -> List[StatisticalOutlier]:
    if len(values) < 3:
        return []
    m = mean(values)
    sd = stdev(values)
    if sd == 0:
        return []
    outliers = []
    for idx, v in enumerate(values):
        z = abs((v - m) / sd)
        if z > threshold:
            outliers.append(
                StatisticalOutlier(
                    index=idx,
                    value=v,
                    method="z_score",
                    score=round(z, 2),
                    limitation_note="Statistical outlier; may represent a legitimate luxury or flagship unit.",
                )
            )
    return outliers


def detect_iqr_outliers(values: List[float], k: float = 1.5) -> List[StatisticalOutlier]:
    if len(values) < 4:
        return []
    sorted_v = sorted(values)
    n = len(sorted_v)
    q1 = sorted_v[n // 4]
    q3 = sorted_v[(3 * n) // 4]
    iqr = q3 - q1
    if iqr == 0:
        return []
    low, high = q1 - k * iqr, q3 + k * iqr
    outliers = []
    for idx, v in enumerate(values):
        if v < low or v > high:
            outliers.append(
                StatisticalOutlier(
                    index=idx,
                    value=v,
                    method="iqr",
                    score=round(v, 2),
                    limitation_note="IQR outlier; verify property segment before treating as an error.",
                )
            )
    return outliers

