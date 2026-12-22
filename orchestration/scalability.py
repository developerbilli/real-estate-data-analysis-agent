"""Performance and scalability utilities: pagination, version-aware cache, and concurrency limits."""

from math import ceil
from typing import Any, Dict, List, Optional, Tuple
from pydantic import BaseModel


class PaginatedResult(BaseModel):
    items: List[Any]
    page: int
    page_size: int
    total_items: int
    total_pages: int


def paginate_records(records: List[Any], page: int = 1, page_size: int = 50) -> PaginatedResult:
    if page < 1 or page_size < 1:
        raise ValueError("page and page_size must be >= 1.")
    total = len(records)
    total_pages = max(1, ceil(total / page_size))
    start = (page - 1) * page_size
    end = start + page_size
    return PaginatedResult(
        items=records[start:end],
        page=page,
        page_size=page_size,
        total_items=total,
        total_pages=total_pages,
    )


class VersionAwareCache:
    """Caches analytical results keyed by (dataset_id, dataset_version, query_key)."""

    def __init__(self) -> None:
        self._store: Dict[Tuple[str, int, str], Any] = {}

    def get(self, dataset_id: str, dataset_version: int, query_key: str) -> Optional[Any]:
        return self._store.get((dataset_id, dataset_version, query_key))

    def set(self, dataset_id: str, dataset_version: int, query_key: str, value: Any) -> None:
        self._store[(dataset_id, dataset_version, query_key)] = value


class ConcurrencyLimitError(RuntimeError):
    """Raised when a user exceeds their concurrent analysis limit."""


class UserConcurrencyLimiter:
    """Enforces per-user concurrent execution limits."""

    def __init__(self, max_concurrent_per_user: int = 2) -> None:
        self.max_concurrent_per_user = max_concurrent_per_user
        self._active: Dict[str, int] = {}

    def acquire(self, user_id: str) -> None:
        curr = self._active.get(user_id, 0)
        if curr >= self.max_concurrent_per_user:
            raise ConcurrencyLimitError(
                f"User '{user_id}' reached max concurrent limit ({self.max_concurrent_per_user})."
            )
        self._active[user_id] = curr + 1

    def release(self, user_id: str) -> None:
        curr = self._active.get(user_id, 0)
        if curr > 0:
            self._active[user_id] = curr - 1

