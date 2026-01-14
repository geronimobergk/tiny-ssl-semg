"""Protocol interface."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProtocolInstance:
    name: str
    params: dict


class Protocol:
    def build(self, manifest: object) -> ProtocolInstance:
        raise NotImplementedError

    def fingerprint(self, instance: ProtocolInstance) -> str:
        raise NotImplementedError
