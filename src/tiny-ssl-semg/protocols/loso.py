"""Example protocol instance logic."""
from __future__ import annotations

from .base import Protocol, ProtocolInstance


class LeaveOneSubjectOut(Protocol):
    def build(self, manifest: object) -> ProtocolInstance:
        return ProtocolInstance(name="loso", params={"subjects": []})

    def fingerprint(self, instance: ProtocolInstance) -> str:
        return f"{instance.name}:{sorted(instance.params.keys())}"
