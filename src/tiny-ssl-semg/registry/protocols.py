"""Protocol registry."""
from __future__ import annotations

from typing import Dict, Type
from mlexp.protocols.base import Protocol

PROTOCOLS: Dict[str, Type[Protocol]] = {}
