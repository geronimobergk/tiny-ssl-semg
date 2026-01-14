"""Shared assertions for protocol outputs."""

from __future__ import annotations

from tiny_ssl_semg.data.splits.types import SplitBundle


def assert_protocol(bundle: SplitBundle) -> None:
    assert bundle.normalization_policy in {"fit_on_train", "fit_on_calibration"}
    assert bundle.ssl_pretrain_scope in {
        "train_subjects_only",
        "all_unlabeled_upper_bound",
    }
