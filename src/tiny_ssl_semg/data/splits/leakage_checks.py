"""Hard invariants: no overlap, no leakage."""

from __future__ import annotations

from .types import SplitBundle


def assert_no_overlap(bundle: SplitBundle) -> None:
    splits = {
        "train": set(bundle.train_ids),
        "val": set(bundle.val_ids),
        "test": set(bundle.test_ids),
        "calibration": set(bundle.calibration_ids),
        "eval": set(bundle.eval_ids),
    }
    names = list(splits.keys())
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            assert splits[left].isdisjoint(splits[right]), f"overlap: {left} vs {right}"
