"""Subject adaptation protocol with contiguous calibration/eval blocks."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple

from tiny_ssl_semg.data.manifest import Manifest
from tiny_ssl_semg.data.splits.types import SplitBundle
from tiny_ssl_semg.identity.hashing import stable_hash

from .base import Protocol


@dataclass(frozen=True)
class SubjectAdaptation(Protocol):
    subject_id: str
    calibration_range: Tuple[int, int]
    eval_range: Tuple[int, int]
    normalization_policy: str = "fit_on_calibration"
    ssl_pretrain_scope: str = "train_subjects_only"
    name: str = field(default="subject_adaptation", init=False)

    def build(self, manifest: Manifest) -> SplitBundle:
        calibration_ids: list[str] = []
        eval_ids: list[str] = []

        for sample in manifest.samples:
            if sample.get("subject") != self.subject_id:
                continue
            if sample.get("is_boundary", False):
                continue
            window_id = sample.get("window_id")
            start_idx = sample.get("start_idx")
            end_idx = sample.get("end_idx")
            if window_id is None or start_idx is None or end_idx is None:
                continue

            if (
                self.calibration_range[0] <= start_idx
                and end_idx <= self.calibration_range[1]
            ):
                calibration_ids.append(window_id)
            elif self.eval_range[0] <= start_idx and end_idx <= self.eval_range[1]:
                eval_ids.append(window_id)

        block_metadata = {
            "calibration": {
                "start_idx": self.calibration_range[0],
                "end_idx": self.calibration_range[1],
            },
            "eval": {
                "start_idx": self.eval_range[0],
                "end_idx": self.eval_range[1],
            },
        }

        return SplitBundle(
            train_ids=[],
            val_ids=[],
            test_ids=[],
            calibration_ids=calibration_ids,
            eval_ids=eval_ids,
            pretrain_ids=[],
            block_metadata=block_metadata,
            normalization_policy=self.normalization_policy,
            ssl_pretrain_scope=self.ssl_pretrain_scope,
        )

    def fingerprint(self, bundle: SplitBundle) -> str:
        payload = {
            "name": self.name,
            "subject_id": self.subject_id,
            "calibration_range": list(self.calibration_range),
            "eval_range": list(self.eval_range),
            "normalization_policy": bundle.normalization_policy,
            "ssl_pretrain_scope": bundle.ssl_pretrain_scope,
        }
        return f"{self.name}:{bundle.ssl_pretrain_scope}:{stable_hash(payload)}"
