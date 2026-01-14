"""Typed schema placeholder; no silent defaults."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PipelineConfig:
    kind: str
    stages: list[str]


@dataclass(frozen=True)
class BudgetConfig:
    encoder_updates_total: int


@dataclass(frozen=True)
class MetricsConfig:
    selection_metric: str
    report: list[str]


@dataclass(frozen=True)
class SslMsmConfig:
    mask_ratio: float
    block_len_ms: int
    full_channel_mask: bool = False


@dataclass(frozen=True)
class SslConfig:
    msm: SslMsmConfig


@dataclass(frozen=True)
class ExperimentConfig:
    name: str
    model: str
    protocol: str
    dataset: str
    seed: int
    pipeline: PipelineConfig
    budget: BudgetConfig
    metrics: MetricsConfig
    ssl: SslConfig
