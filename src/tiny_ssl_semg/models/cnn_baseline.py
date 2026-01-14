"""Placeholder CNN baseline model."""

from __future__ import annotations

from .base import Model


class CnnBaseline(Model):
    def forward(self, batch: object) -> object:
        return batch
