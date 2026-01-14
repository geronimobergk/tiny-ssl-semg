"""Model registry."""

from __future__ import annotations

from typing import Dict, Type
from tiny_ssl_semg.models.base import Model

MODELS: Dict[str, Type[Model]] = {}
