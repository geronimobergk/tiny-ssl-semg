"""Fill derived fields and emit resolved config."""

from __future__ import annotations

from pathlib import Path
import json


def write_resolved_config(run_dir: Path, config: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "resolved_config.json").write_text(json.dumps(config, indent=2))
