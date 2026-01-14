"""SSL pretrain scope invariants."""

from __future__ import annotations

from tiny_ssl_semg.data.manifest import Manifest
from tiny_ssl_semg.protocols.loso_cross_subject import LeaveOneSubjectOutCrossSubject


def _subject_lookup(manifest: Manifest) -> dict[str, str]:
    return {sample["window_id"]: sample["subject"] for sample in manifest.samples}


def test_ssl_scope_primary_excludes_test_subject() -> None:
    samples = []
    for subject in ["s1", "s2", "s3"]:
        for idx in range(2):
            samples.append({"subject": subject, "window_id": f"{subject}-{idx}"})
    manifest = Manifest(dataset_name="fixture", samples=samples)

    protocol = LeaveOneSubjectOutCrossSubject(
        test_subject="s3",
        ssl_pretrain_scope="train_subjects_only",
    )
    bundle = protocol.build(manifest)
    assert bundle.pretrain_ids
    lookup = _subject_lookup(manifest)
    pretrain_subjects = {lookup[window_id] for window_id in bundle.pretrain_ids}
    assert "s3" not in pretrain_subjects


def test_ssl_scope_upper_bound_includes_test_subject_and_labels() -> None:
    samples = []
    for subject in ["s1", "s2", "s3"]:
        for idx in range(2):
            samples.append({"subject": subject, "window_id": f"{subject}-{idx}"})
    manifest = Manifest(dataset_name="fixture", samples=samples)

    protocol = LeaveOneSubjectOutCrossSubject(
        test_subject="s3",
        ssl_pretrain_scope="all_unlabeled_upper_bound",
    )
    bundle = protocol.build(manifest)
    assert bundle.pretrain_ids
    lookup = _subject_lookup(manifest)
    pretrain_subjects = {lookup[window_id] for window_id in bundle.pretrain_ids}
    assert "s3" in pretrain_subjects
    assert "all_unlabeled_upper_bound" in protocol.fingerprint(bundle)
