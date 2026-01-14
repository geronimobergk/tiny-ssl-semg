"""Split-safe transforms (fit on train/calibration only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from tiny_ssl_semg.identity.hashing import stable_hash


@dataclass
class SplitLocalNormalizer:
    fit_ids_hash: str | None = None

    def fit(self, ids: Iterable[str]) -> None:
        ids_list = list(ids)
        if not ids_list:
            raise ValueError("fit() requires at least one id")
        self.fit_ids_hash = stable_hash(ids_list)

    def apply(self, ids: Iterable[str]) -> list[str]:
        if self.fit_ids_hash is None:
            raise RuntimeError("apply() called before fit()")
        return list(ids)
