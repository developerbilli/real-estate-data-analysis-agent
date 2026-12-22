"""Pytest session configuration."""

import os

os.environ.setdefault("APP_JWT_SECRET", "test-secret-key-at-least-32-chars-long-12345")
