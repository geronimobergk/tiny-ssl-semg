"""Checkpoint policy derived from config."""

from __future__ import annotations


def should_checkpoint(step: int, metric: float) -> bool:
    return False
