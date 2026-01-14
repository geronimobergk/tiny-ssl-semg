"""Split bundle type definitions."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class SplitBundle:
    train_ids: list[str]
    val_ids: list[str]
    test_ids: list[str]
    calibration_ids: list[str]
    eval_ids: list[str]
    pretrain_ids: list[str]
    block_metadata: dict[str, dict[str, int]] = field(default_factory=dict)
    normalization_policy: str = "fit_on_train"
    ssl_pretrain_scope: str = "train_subjects_only"
