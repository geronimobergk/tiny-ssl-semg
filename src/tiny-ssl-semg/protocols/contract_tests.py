"""Shared assertions for protocol outputs."""
from __future__ import annotations

from .base import ProtocolInstance


def assert_protocol(instance: ProtocolInstance) -> None:
    assert instance.name
