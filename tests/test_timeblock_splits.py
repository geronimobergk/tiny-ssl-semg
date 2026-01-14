"""Time-block contiguity and boundary discard invariants."""

from __future__ import annotations

from tiny_ssl_semg.data.manifest import Manifest
from tiny_ssl_semg.data.splits.leakage_checks import assert_no_overlap
from tiny_ssl_semg.data.windowing import WindowingSpec, window_session
from tiny_ssl_semg.protocols.subject_adaptation import SubjectAdaptation


def _build_manifest() -> tuple[Manifest, dict[str, dict[str, int]], set[str]]:
    spec = WindowingSpec(window_len_samples=100, hop_len_samples=50)
    result = window_session(
        num_samples=1000,
        spec=spec,
        id_fields={"subject": "s1", "exercise": "B", "rep": 1},
        boundary_indices=[500],
    )
    samples = []
    index = {}
    for window in result.windows:
        samples.append(
            {
                "window_id": window.window_id,
                "subject": "s1",
                "start_idx": window.start_idx,
                "end_idx": window.end_idx,
                "is_boundary": window.is_boundary,
            }
        )
        index[window.window_id] = {
            "start_idx": window.start_idx,
            "end_idx": window.end_idx,
        }
    boundary_ids = {w.window_id for w in result.windows if w.is_boundary}
    return Manifest(dataset_name="fixture", samples=samples), index, boundary_ids


def _assert_contiguous(ids: list[str], index: dict[str, dict[str, int]]) -> None:
    if len(ids) < 2:
        return
    starts = sorted(index[window_id]["start_idx"] for window_id in ids)
    hop = starts[1] - starts[0]
    assert hop > 0
    for prev, cur in zip(starts, starts[1:]):
        assert cur - prev == hop


def test_timeblock_contiguity_and_boundary_discard() -> None:
    manifest, index, boundary_ids = _build_manifest()
    protocol = SubjectAdaptation(
        subject_id="s1",
        calibration_range=(0, 300),
        eval_range=(600, 900),
    )
    bundle = protocol.build(manifest)

    assert_no_overlap(bundle)
    assert bundle.calibration_ids
    assert bundle.eval_ids
    _assert_contiguous(bundle.calibration_ids, index)
    _assert_contiguous(bundle.eval_ids, index)

    assert boundary_ids
    assert boundary_ids.isdisjoint(bundle.calibration_ids)
    assert boundary_ids.isdisjoint(bundle.eval_ids)

    assert bundle.block_metadata["calibration"]["start_idx"] == 0
    assert bundle.block_metadata["calibration"]["end_idx"] == 300
    assert bundle.block_metadata["eval"]["start_idx"] == 600
    assert bundle.block_metadata["eval"]["end_idx"] == 900
