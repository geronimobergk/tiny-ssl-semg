"""Pretraining runner placeholder (encoder-only checkpoint)."""

from __future__ import annotations

from pathlib import Path


def pretrain_encoder(output_dir: Path, encoder: object, objective: object) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "encoder_only.pt"
    checkpoint_path.write_text("encoder placeholder")
    return checkpoint_path
