"""Leakage tests for split overlap."""

from __future__ import annotations

import pytest

from tiny_ssl_semg.data.splits.leakage_checks import assert_no_overlap
from tiny_ssl_semg.data.splits.types import SplitBundle


def test_no_overlap_passes() -> None:
    bundle = SplitBundle(
        train_ids=["train-1"],
        val_ids=["val-1"],
        test_ids=["test-1"],
        calibration_ids=["cal-1"],
        eval_ids=["eval-1"],
        pretrain_ids=["train-1", "val-1"],
        block_metadata={},
        normalization_policy="fit_on_train",
        ssl_pretrain_scope="train_subjects_only",
    )
    assert_no_overlap(bundle)


def test_no_overlap_fails() -> None:
    bundle = SplitBundle(
        train_ids=["dup"],
        val_ids=["dup"],
        test_ids=[],
        calibration_ids=[],
        eval_ids=[],
        pretrain_ids=[],
        block_metadata={},
        normalization_policy="fit_on_train",
        ssl_pretrain_scope="train_subjects_only",
    )
    with pytest.raises(AssertionError):
        assert_no_overlap(bundle)
