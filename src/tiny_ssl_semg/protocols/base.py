"""Protocol interface."""

from __future__ import annotations

from dataclasses import dataclass

from tiny_ssl_semg.data.manifest import Manifest
from tiny_ssl_semg.data.splits.types import SplitBundle


@dataclass(frozen=True)
class ProtocolSpec:
    name: str
    params: dict


class Protocol:
    name: str = "protocol"

    def build(self, manifest: Manifest) -> SplitBundle:
        raise NotImplementedError

    def fingerprint(self, bundle: SplitBundle) -> str:
        raise NotImplementedError
