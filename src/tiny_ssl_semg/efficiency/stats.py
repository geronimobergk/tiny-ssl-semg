"""Params, MACs, and inference cost helpers."""

from __future__ import annotations


def estimate(model: object) -> dict:
    return {"params": 0, "macs_per_window": 0, "receptive_field_ms": 0}


def macs_per_sec(macs_per_window: float, hop_seconds: float) -> float:
    if hop_seconds <= 0:
        raise ValueError("hop_seconds must be positive")
    return macs_per_window / hop_seconds


def assert_receptive_field(receptive_field_ms: float, min_ms: float = 200.0) -> None:
    if receptive_field_ms < min_ms:
        raise ValueError(f"receptive_field_ms {receptive_field_ms} < {min_ms}")


def assert_efficiency_invariants(
    supervised: dict, ssl: dict, min_rf_ms: float = 200.0
) -> None:
    if supervised["params"] != ssl["params"]:
        raise ValueError("encoder params differ between supervised and SSL")
    if supervised["receptive_field_ms"] != ssl["receptive_field_ms"]:
        raise ValueError("receptive field differs between supervised and SSL")
    if macs_per_sec(
        supervised["macs_per_window"], supervised["hop_seconds"]
    ) != macs_per_sec(ssl["macs_per_window"], ssl["hop_seconds"]):
        raise ValueError("MACs/sec differs between supervised and SSL")
    assert_receptive_field(supervised["receptive_field_ms"], min_rf_ms)
