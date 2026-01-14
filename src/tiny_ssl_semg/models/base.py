"""Model interface."""

from __future__ import annotations


class Model:
    def forward(self, batch: object) -> object:
        raise NotImplementedError
