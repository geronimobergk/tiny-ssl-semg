"""Lightweight wall-time sampling."""

from __future__ import annotations

import time
from contextlib import contextmanager


@contextmanager
def wall_time() -> float:
    start = time.time()
    yield start
