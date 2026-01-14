"""Split-local normalization invariants."""

from __future__ import annotations

import pytest

from tiny_ssl_semg.data.transforms import SplitLocalNormalizer
from tiny_ssl_semg.identity.hashing import stable_hash


def test_split_local_normalization_cross_subject() -> None:
    normalizer = SplitLocalNormalizer()
    train_ids = ["train-1", "train-2"]
    normalizer.fit(train_ids)
    assert normalizer.fit_ids_hash == stable_hash(train_ids)
    normalizer.apply(["val-1", "test-1"])


def test_split_local_normalization_adaptation() -> None:
    normalizer = SplitLocalNormalizer()
    calibration_ids = ["cal-1", "cal-2"]
    normalizer.fit(calibration_ids)
    assert normalizer.fit_ids_hash == stable_hash(calibration_ids)
    normalizer.apply(["eval-1"])


def test_split_local_normalization_requires_fit() -> None:
    normalizer = SplitLocalNormalizer()
    with pytest.raises(RuntimeError):
        normalizer.apply(["train-1"])
