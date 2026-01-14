"""Deterministic window extraction with stable IDs."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Iterable, Mapping

from tiny_ssl_semg.identity.hashing import stable_hash
from tiny_ssl_semg.identity.ids import sample_id


@dataclass(frozen=True)
class WindowingSpec:
    window_len_samples: int
    hop_len_samples: int
    discard_boundaries: bool = True


@dataclass(frozen=True)
class Window:
    window_id: str
    start_idx: int
    end_idx: int
    is_boundary: bool


@dataclass(frozen=True)
class WindowingResult:
    windows: list[Window]
    discarded_boundary_ids: list[str]
    spec_hash: str


def windowing_hash(spec: WindowingSpec) -> str:
    return stable_hash(asdict(spec))


def window_session(
    *,
    num_samples: int,
    spec: WindowingSpec,
    id_fields: Mapping[str, str | int],
    boundary_indices: Iterable[int] = (),
) -> WindowingResult:
    boundary_set = set(boundary_indices)
    windows: list[Window] = []
    discarded: list[str] = []
    spec_hash = windowing_hash(spec)

    if spec.window_len_samples <= 0 or spec.hop_len_samples <= 0:
        raise ValueError("window_len_samples and hop_len_samples must be positive")
    if num_samples < spec.window_len_samples:
        return WindowingResult(
            windows=[], discarded_boundary_ids=[], spec_hash=spec_hash
        )

    for start_idx in range(
        0, num_samples - spec.window_len_samples + 1, spec.hop_len_samples
    ):
        end_idx = start_idx + spec.window_len_samples
        is_boundary = any(start_idx <= b < end_idx for b in boundary_set)
        fields = {k: str(v) for k, v in id_fields.items()}
        fields.update({"start_idx": str(start_idx), "end_idx": str(end_idx)})
        window_id = sample_id(fields)
        windows.append(
            Window(
                window_id=window_id,
                start_idx=start_idx,
                end_idx=end_idx,
                is_boundary=is_boundary,
            )
        )
        if spec.discard_boundaries and is_boundary:
            discarded.append(window_id)

    return WindowingResult(
        windows=windows,
        discarded_boundary_ids=discarded,
        spec_hash=spec_hash,
    )
