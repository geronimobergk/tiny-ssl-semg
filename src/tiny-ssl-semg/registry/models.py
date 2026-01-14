"""Model registry."""
from __future__ import annotations

from typing import Dict, Type
from mlexp.models.base import Model

MODELS: Dict[str, Type[Model]] = {}
