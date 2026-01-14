"""Leave-one-subject-out cross-subject protocol."""

from __future__ import annotations

from dataclasses import dataclass, field
from tiny_ssl_semg.data.manifest import Manifest
from tiny_ssl_semg.data.splits.types import SplitBundle
from tiny_ssl_semg.identity.hashing import stable_hash

from .base import Protocol


@dataclass(frozen=True)
class LeaveOneSubjectOutCrossSubject(Protocol):
    test_subject: str
    val_subjects: tuple[str, ...] = ()
    ssl_pretrain_scope: str = "train_subjects_only"
    name: str = field(default="loso_cross_subject", init=False)

    def build(self, manifest: Manifest) -> SplitBundle:
        train_ids: list[str] = []
        val_ids: list[str] = []
        test_ids: list[str] = []

        for sample in manifest.samples:
            subject = sample.get("subject")
            window_id = sample.get("window_id")
            if subject is None or window_id is None:
                continue
            if subject == self.test_subject:
                test_ids.append(window_id)
            elif subject in self.val_subjects:
                val_ids.append(window_id)
            else:
                train_ids.append(window_id)

        pretrain_ids = list(train_ids)
        pretrain_ids.extend(val_ids)
        if self.ssl_pretrain_scope == "all_unlabeled_upper_bound":
            pretrain_ids.extend(test_ids)
        elif self.ssl_pretrain_scope != "train_subjects_only":
            raise ValueError(
                f"unsupported ssl_pretrain_scope: {self.ssl_pretrain_scope}"
            )

        return SplitBundle(
            train_ids=train_ids,
            val_ids=val_ids,
            test_ids=test_ids,
            calibration_ids=[],
            eval_ids=[],
            pretrain_ids=pretrain_ids,
            block_metadata={},
            normalization_policy="fit_on_train",
            ssl_pretrain_scope=self.ssl_pretrain_scope,
        )

    def fingerprint(self, bundle: SplitBundle) -> str:
        payload = {
            "name": self.name,
            "test_subject": self.test_subject,
            "val_subjects": list(self.val_subjects),
            "normalization_policy": bundle.normalization_policy,
            "ssl_pretrain_scope": bundle.ssl_pretrain_scope,
        }
        return f"{self.name}:{bundle.ssl_pretrain_scope}:{stable_hash(payload)}"
