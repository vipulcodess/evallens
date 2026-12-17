"""Pytest configuration ensuring isolated in-memory eval DB by default in tests."""

import os

from app.config import get_settings

os.environ.setdefault("EVALLENS_EVAL_DB_PATH", ":memory:")
get_settings.cache_clear()
