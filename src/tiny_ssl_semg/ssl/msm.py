"""Masked signal modeling objective (minimal stub)."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MaskingSpec:
    mask_ratio: float
    block_len_ms: int
    full_channel_mask: bool = False


def validate_masking(spec: MaskingSpec) -> None:
    if not 0.0 < spec.mask_ratio < 1.0:
        raise ValueError("mask_ratio must be between 0 and 1")
    if spec.block_len_ms <= 0:
        raise ValueError("block_len_ms must be positive")


def build_mask_indices(num_samples: int, spec: MaskingSpec) -> list[tuple[int, int]]:
    validate_masking(spec)
    if num_samples <= 0:
        return []
    masked = max(1, int(num_samples * spec.mask_ratio))
    return [(0, min(masked, num_samples))]
