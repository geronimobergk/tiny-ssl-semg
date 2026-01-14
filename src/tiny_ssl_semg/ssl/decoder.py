"""Lightweight reconstruction head placeholder."""

from __future__ import annotations


class ReconstructionDecoder:
    def __init__(self, output_dim: int) -> None:
        self.output_dim = output_dim

    def forward(self, features: object) -> object:
        return features
