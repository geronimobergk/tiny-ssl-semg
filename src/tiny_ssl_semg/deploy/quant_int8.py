"""INT8 post-training quantization stub."""

from __future__ import annotations

from pathlib import Path


def quantize_int8(onnx_path: Path, output_path: Path) -> Path:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(f"quantized from {onnx_path.name}")
    return output_path
