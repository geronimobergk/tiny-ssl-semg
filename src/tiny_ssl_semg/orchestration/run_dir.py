"""Run identity to directory structure."""

from __future__ import annotations

from pathlib import Path


def run_directory(root: Path, run_id: str) -> Path:
    return root / run_id
