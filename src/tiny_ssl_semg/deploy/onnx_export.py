"""ONNX export stub."""

from __future__ import annotations

from pathlib import Path


def export_onnx(model: object, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("onnx placeholder")
    return output_path
