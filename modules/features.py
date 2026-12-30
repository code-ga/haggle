from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA
import torch

PCA_COMPONENTS = 16
PCA_STRIDE = 100
PCA_SEED = 42


def change(
    x: NDArray[np.floating] | Sequence[Sequence[float]],
    lags: Sequence[int] = (1, 2, 3, 5, 10),
) -> NDArray[np.float32]:
    """How much the screen changes: each second against the one `lag` seconds before and after it (1 at the edges)."""
    arr: NDArray[np.float32] = np.asarray(x, dtype=np.float32)
    return change_tensor(torch.from_numpy(arr), lags).numpy()


def extract_features(
    pca: PCA,
    embeddings: NDArray[np.floating],
    clip_prompts: list[NDArray[np.floating]] | None = None,
) -> NDArray[np.float32]:
    """Extract features from embeddings using PCA and change metrics."""
    arr = torch.as_tensor(embeddings, dtype=torch.float32)
    pca_mean = torch.as_tensor(pca.mean_, dtype=torch.float32)
    pca_components = torch.as_tensor(pca.components_, dtype=torch.float32)
    prompts = [
        torch.as_tensor(clip_prompt, dtype=torch.float32)
        for clip_prompt in (clip_prompts if clip_prompts is not None else [])
    ]
    feats = extract_features_tensor(arr, pca_mean, pca_components, prompts)
    print(f"Extracted features: embeddings={arr.shape}, combined={feats.shape}")
    return feats.numpy()


def change_tensor(
    embeddings: torch.Tensor,
    lags: Sequence[int] = (1, 2, 3, 5, 10),
) -> torch.Tensor:
    """Compute frame-change features without leaving the tensor device."""
    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected 2D embedding tensor (seconds, dims), got {embeddings.ndim}D"
        )

    n_seconds = embeddings.shape[0]
    if n_seconds == 0:
        return embeddings.new_empty((0, len(lags) * 2))

    columns = []
    for lag in lags:
        if lag < 0:
            raise ValueError(f"lag must be non-negative, got {lag}")
        before_after = embeddings.new_ones((n_seconds, 2))
        if 0 < lag < n_seconds:
            same = (embeddings[:-lag] * embeddings[lag:]).sum(dim=1)
            before_after[lag:, 0] = same
            before_after[:-lag, 1] = same
        columns.append(before_after)
    return torch.cat(columns, dim=1)


def extract_features_tensor(
    embeddings: torch.Tensor,
    pca_mean: torch.Tensor,
    pca_components: torch.Tensor,
    clip_prompts: list[torch.Tensor] | None = None,
) -> torch.Tensor:
    """Extract model features using tensors already placed on the target device."""
    if embeddings.ndim != 2:
        raise ValueError(
            f"Expected 2D embedding tensor (seconds, dims), got {embeddings.ndim}D"
        )

    frame_change = change_tensor(embeddings)
    frame_embedding = (embeddings - pca_mean) @ pca_components.T
    if clip_prompts is not None and len(clip_prompts):
        normalized_embeddings = torch.nn.functional.normalize(embeddings, dim=1)
        category_max_similarities = [
            (
                normalized_embeddings
                @ torch.nn.functional.normalize(category_prompt, dim=1).T
            ).max(dim=1).values
            for category_prompt in clip_prompts
        ]
        prompt_features = torch.stack(category_max_similarities, dim=1).mean(
            dim=1, keepdim=True
        )
        print(
            f"Extracted features: embeddings={embeddings.shape}, "
            f"frame_change={frame_change.shape}, "
            f"prompt_features={prompt_features.shape}"
        )
    else:
        prompt_features = embeddings.new_empty((embeddings.shape[0], 0))

    print(
        f"Extracted features: embeddings={embeddings.shape}, "
        f"frame_change={frame_change.shape}, "
        f"prompt_features={prompt_features.shape}"
    )
    return torch.cat((frame_change, frame_embedding, prompt_features), dim=1)
