"""Read/write SplitBundle as artifact."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from .types import SplitBundle


def write_splits(path: Path, bundle: SplitBundle) -> None:
    path.write_text(json.dumps(asdict(bundle), indent=2))
