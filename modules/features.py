from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA

PCA_COMPONENTS = 16
PCA_STRIDE = 100
PCA_SEED = 42


def change(
    x: NDArray[np.floating] | Sequence[Sequence[float]],
    lags: Sequence[int] = (1, 2, 3, 5, 10),
) -> NDArray[np.float32]:
    """How much the screen changes: each second against the one `lag` seconds before and after it (1 at the edges)."""
    arr: NDArray[np.float32] = np.asarray(x, dtype=np.float32)
    if arr.ndim != 2:
        raise ValueError(
            f"Expected 2D embedding array (seconds, dims), got {arr.ndim}D"
        )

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
            same: NDArray[np.float32] = (arr[:-lag] * arr[lag:]).sum(
                axis=1, dtype=np.float32
            )
            before_after[lag:, 0] = same
            before_after[:-lag, 1] = same
        columns.append(before_after)

    return np.hstack(columns).astype(np.float32, copy=False)


def extract_features(
    pca: PCA,
    embeddings: NDArray[np.floating],
    clip_prompts:NDArray[np.floating] | None = None,
) -> NDArray[np.float32]:
    """Extract features from embeddings using PCA and change metrics."""
    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected 2D embedding array (seconds, dims), got {embeddings.ndim}D"
        )
    if clip_prompts is not None and clip_prompts.ndim != 2:
        raise ValueError(
            f"Expected 2D clip_prompts array (prompts, dims), got {clip_prompts.ndim}D"
        )

    # Compare each frame embedding against the prompt embeddings (if provided)
    prompt_feats: list[NDArray[np.float32]] = []
    if clip_prompts is not None and clip_prompts.shape[0] > 0:
        # Dot product along the embedding axis (matches L2-normalised CLIP rows)
        prompt_feats.append((embeddings @ clip_prompts.T).astype(np.float32))
    prompt_feats_np = np.hstack(prompt_feats) if prompt_feats else np.empty((embeddings.shape[0], 0), dtype=np.float32)
    # print(f"Extracted features: embeddings={embeddings.shape}, prompt_feats={prompt_feats_np.shape}")

    frame_change = change(embeddings)
    frame_embedding = pca.transform(embeddings)
    feats = np.hstack([frame_change, frame_embedding, prompt_feats_np])
    print(f"Extracted features: frame_change={frame_change.shape}, frame_embedding={frame_embedding.shape}, prompt_feats={prompt_feats_np.shape}, combined={feats.shape}")
    return np.asarray(feats, dtype=np.float32)
