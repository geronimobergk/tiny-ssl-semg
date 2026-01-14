"""Compute budget accounting helpers."""

from __future__ import annotations


def total_encoder_updates(stage_updates: dict[str, int]) -> int:
    total = 0
    for name, updates in stage_updates.items():
        if updates < 0:
            raise ValueError(f"negative updates for {name}")
        total += updates
    return total


def assert_compute_matched(
    supervised_updates: int,
    pretrain_updates: int,
    probe_updates: int,
    adapt_updates: int = 0,
) -> None:
    total_ssl = pretrain_updates + probe_updates + adapt_updates
    if supervised_updates != total_ssl:
        raise ValueError(
            "encoder update mismatch: supervised=%s ssl_total=%s"
            % (supervised_updates, total_ssl)
        )
