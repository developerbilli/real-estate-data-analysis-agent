"""Domain-specific normalizers adapted from the Price Intelligence System."""

import re
from typing import Optional

LOCALITY_ALIASES = {
    "s.g. highway": "SG Highway",
    "sg highway": "SG Highway",
    "sarkhej gandhinagar highway": "SG Highway",
    "prahladnagar": "Prahlad Nagar",
    "prahlad nagar": "Prahlad Nagar",
}


def parse_price_to_inr(price_val) -> Optional[float]:
    """Parse Indian real estate price strings (e.g., '₹65 Lac', '1.2 Cr', '6500000') to INR."""
    if price_val is None:
        return None
    if isinstance(price_val, (int, float)):
        return float(price_val)

    s = str(price_val).replace("₹", "").replace("Rs", "").replace(",", "").strip()
    if not s or s.lower() in ("none", "null", "price on request", "na"):
        return None

    m = re.search(r"[\d.]+", s)
    if not m:
        return None
    num = float(m.group(0))

    lower = s.lower()
    if "crore" in lower or "cr" in lower:
        return num * 10_000_000.0
    if "lakh" in lower or "lac" in lower or lower.endswith("l"):
        return num * 100_000.0
    return num


def parse_area_sqft(area_val) -> Optional[float]:
    """Parse area strings (e.g., '1,200 sqft', '1000-1200') to canonical sq.ft."""
    if area_val is None:
        return None
    if isinstance(area_val, (int, float)):
        return float(area_val)

    s = str(area_val).lower().replace(",", "").replace("sqft", "").replace("sq.ft", "").strip()
    if not s:
        return None
    if "-" in s:
        parts = s.split("-")
        try:
            return (float(parts[0].strip()) + float(parts[1].strip())) / 2.0
        except ValueError:
            return None
    try:
        return float(s)
    except ValueError:
        return None


def normalize_locality(locality: str) -> str:
    """Resolve common locality spelling variants to a canonical name."""
    cleaned = " ".join(str(locality or "").split()).strip()
    return LOCALITY_ALIASES.get(cleaned.lower(), cleaned)

