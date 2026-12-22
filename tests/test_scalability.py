"""Tests for P1 pagination, version-aware caching, concurrency limits, and 10k-row speed."""

import time
import pytest

from metrics.inventory_metrics import compute_inventory_summary
from orchestration.scalability import (
    ConcurrencyLimitError,
    UserConcurrencyLimiter,
    VersionAwareCache,
    paginate_records,
)


def test_pagination_and_version_aware_cache():
    items = list(range(120))
    p2 = paginate_records(items, page=2, page_size=50)
    assert len(p2.items) == 50
    assert p2.items[0] == 50
    assert p2.total_pages == 3

    cache = VersionAwareCache()
    cache.set("ds_1", 1, "avg_price", 5000.0)
    assert cache.get("ds_1", 1, "avg_price") == 5000.0
    assert cache.get("ds_1", 2, "avg_price") is None  # version-aware miss


def test_per_user_concurrency_limiter():
    limiter = UserConcurrencyLimiter(max_concurrent_per_user=2)
    limiter.acquire("alice")
    limiter.acquire("alice")
    with pytest.raises(ConcurrencyLimitError):
        limiter.acquire("alice")
    limiter.release("alice")
    limiter.acquire("alice")


def test_10k_units_aggregation_performance():
    rows = [
        {"unit_id": f"U-{i}", "project_id": "P-1", "availability_status": "Available" if i % 2 == 0 else "Sold"}
        for i in range(10_000)
    ]
    t0 = time.perf_counter()
    inv = compute_inventory_summary(rows)
    elapsed = time.perf_counter() - t0
    assert inv["total_units"] == 10_000
    assert elapsed < 1.0

