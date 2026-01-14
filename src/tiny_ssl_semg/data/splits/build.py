"""Build splits from manifest and protocol."""

from __future__ import annotations

from .types import SplitBundle
from tiny_ssl_semg.protocols.base import Protocol


def build_splits(manifest: object, protocol: Protocol) -> SplitBundle:
    return protocol.build(manifest)
