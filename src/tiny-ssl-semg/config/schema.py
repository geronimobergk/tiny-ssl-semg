"""Typed schema placeholder; no silent defaults."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    model: str
    protocol: str
    dataset: str
    seed: int
