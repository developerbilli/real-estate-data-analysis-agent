"""Tests for domain normalizers and constants adapted from Price Intelligence System."""

from profiling.domain_constants import MAX_ALLOWED_PSF, MIN_ALLOWED_PSF
from profiling.normalizers import normalize_locality, parse_area_sqft, parse_price_to_inr


def test_parse_price_to_inr():
    assert parse_price_to_inr("₹65 Lac") == 6_500_000.0
    assert parse_price_to_inr("1.2 Cr") == 12_000_000.0
    assert parse_price_to_inr("Price on Request") is None


def test_parse_area_sqft():
    assert parse_area_sqft("1,200 sqft") == 1200.0
    assert parse_area_sqft("1000-1200") == 1100.0


def test_normalize_locality_and_constants():
    assert normalize_locality("S.G. Highway") == "SG Highway"
    assert normalize_locality("Prahladnagar") == "Prahlad Nagar"
    assert MIN_ALLOWED_PSF == 1000.0
    assert MAX_ALLOWED_PSF == 100000.0

