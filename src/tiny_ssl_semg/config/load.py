"""Layering: base + profile + overrides => resolved config."""
from __future__ import annotations

from pathlib import Path


def load_config(base_dir: Path, profile: str) -> dict:
    # Placeholder implementation for structure only.
    return {"base_dir": str(base_dir), "profile": profile}
