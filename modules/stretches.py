from collections.abc import Iterable, Sequence
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from scipy.ndimage import uniform_filter1d

Float1D = NDArray[np.float64]
Int1D = NDArray[np.int_]
Segment = tuple[float, float]
Interval = tuple[int, int]


class VideoRecord(TypedDict):
    id: str
    duration: float
    person: str
    segments: list[Segment]


def stretches(
    chance: Float1D | NDArray[np.floating] | Sequence[float],
    threshold: float = 0.4,
    width: int = 1,
    min_seconds: int = 3,
    max_gap: int = 0,
) -> list[Interval]:
    """Convert per-second unfocused probabilities into merged (start, end) intervals."""
    if width < 1:
        raise ValueError(f"width must be >= 1, got {width}")
    if min_seconds < 0:
        raise ValueError(f"min_seconds must be >= 0, got {min_seconds}")
    if max_gap < 0:
        raise ValueError(f"max_gap must be >= 0, got {max_gap}")

    arr: Float1D = np.asarray(chance, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected 1D chance array, got {arr.ndim}D")
    if arr.size == 0:
        return []

    smoothed: Float1D = uniform_filter1d(arr, size=width, mode="nearest")
    # Append 0.0 sentinel so a trailing run closes cleanly without mutating the array.
    values: list[float] = [*smoothed.tolist(), 0.0]

    runs: list[list[int]] = []
    run_start: int | None = None
    for idx, prob in enumerate(values):
        if prob > threshold and run_start is None:
            run_start = idx
        elif prob <= threshold and run_start is not None:
            runs.append([run_start, idx])
            run_start = None

    merged: list[list[int]] = []
    for seg_start, seg_end in runs:
        if merged and seg_start - merged[-1][1] <= max_gap:
            merged[-1][1] = seg_end
        else:
            merged.append([seg_start, seg_end])

    return [
        (seg_start, seg_end)
        for seg_start, seg_end in merged
        if seg_end - seg_start >= min_seconds
    ]
