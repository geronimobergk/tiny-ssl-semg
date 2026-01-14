"""Stable sample_id derivation from semantic fields."""

from __future__ import annotations

from typing import Mapping


def sample_id(fields: Mapping[str, object]) -> str:
    # Placeholder: join semantic fields in a stable order.
    items = [f"{k}={fields[k]}" for k in sorted(fields)]
    return "|".join(items)
