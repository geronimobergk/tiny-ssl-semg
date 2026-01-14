"""Efficiency invariants across supervised vs SSL pipelines."""

from __future__ import annotations

import pytest

from tiny_ssl_semg.efficiency.stats import assert_efficiency_invariants


def test_efficiency_invariants_match() -> None:
    supervised = {
        "params": 1234,
        "macs_per_window": 1000.0,
        "hop_seconds": 0.01,
        "receptive_field_ms": 200.0,
    }
    ssl = {
        "params": 1234,
        "macs_per_window": 1000.0,
        "hop_seconds": 0.01,
        "receptive_field_ms": 200.0,
    }
    assert_efficiency_invariants(supervised, ssl)


def test_efficiency_invariants_fail_on_mismatch() -> None:
    supervised = {
        "params": 1234,
        "macs_per_window": 1000.0,
        "hop_seconds": 0.01,
        "receptive_field_ms": 200.0,
    }
    ssl = {
        "params": 1234,
        "macs_per_window": 1200.0,
        "hop_seconds": 0.01,
        "receptive_field_ms": 200.0,
    }
    with pytest.raises(ValueError):
        assert_efficiency_invariants(supervised, ssl)


def test_efficiency_invariants_fail_on_receptive_field() -> None:
    supervised = {
        "params": 1234,
        "macs_per_window": 1000.0,
        "hop_seconds": 0.01,
        "receptive_field_ms": 150.0,
    }
    ssl = {
        "params": 1234,
        "macs_per_window": 1000.0,
        "hop_seconds": 0.01,
        "receptive_field_ms": 150.0,
    }
    with pytest.raises(ValueError):
        assert_efficiency_invariants(supervised, ssl)
