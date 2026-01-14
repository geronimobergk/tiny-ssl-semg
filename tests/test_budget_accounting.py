"""Compute-matched budget accounting invariants."""

from __future__ import annotations

import pytest

from tiny_ssl_semg.training.budget import assert_compute_matched


def test_compute_matched_budget_passes() -> None:
    assert_compute_matched(
        supervised_updates=100, pretrain_updates=60, probe_updates=40
    )


def test_compute_matched_budget_fails() -> None:
    with pytest.raises(ValueError):
        assert_compute_matched(
            supervised_updates=100, pretrain_updates=60, probe_updates=30
        )
