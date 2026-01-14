"""Build/read manifest; manifest is canonical 'what exists'."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Manifest:
    dataset_name: str
    samples: list[dict]
