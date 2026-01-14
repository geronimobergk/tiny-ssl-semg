"""Placeholder tiny TCN model."""

from __future__ import annotations

from .base import Model


class TinyTCN(Model):
    def forward(self, batch: object) -> object:
        return batch
