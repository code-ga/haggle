from collections.abc import Sequence
import numpy as np
from numpy.typing import NDArray


def change(
    x: NDArray[np.floating] | Sequence[Sequence[float]],
    lags: Sequence[int] = (1, 2, 3, 5, 10),
) -> NDArray[np.float32]:
    """How much the screen changes: each second against the one `lag` seconds before and after it (1 at the edges)."""
    arr: NDArray[np.float32] = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D embedding array (seconds, dims), got {arr.ndim}D")

    n_seconds = int(arr.shape[0])
    if n_seconds == 0:
        return np.empty((0, len(lags) * 2), dtype=np.float32)

    columns: list[NDArray[np.float32]] = []
    for lag in lags:
        if lag < 0:
            raise ValueError(f"lag must be non-negative, got {lag}")
        before_after: NDArray[np.float32] = np.ones((n_seconds, 2), dtype=np.float32)
        if 0 < lag < n_seconds:
            # Dot product along the embedding axis (matches L2-normalised CLIP rows)
            same: NDArray[np.float32] = (arr[:-lag] * arr[lag:]).sum(axis=1, dtype=np.float32)
            before_after[lag:, 0] = same
            before_after[:-lag, 1] = same
        columns.append(before_after)

    return np.hstack(columns).astype(np.float32, copy=False)