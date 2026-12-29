from typing import TypeAlias, TypeGuard

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import Dataset

TensorPair: TypeAlias = tuple[torch.Tensor, torch.Tensor]
TensorBatch: TypeAlias = list[TensorPair] | list[torch.Tensor]


def _is_labeled_batch(batch: TensorBatch) -> TypeGuard[list[TensorPair]]:
    return isinstance(batch[0], tuple)


def _is_unlabeled_batch(batch: TensorBatch) -> TypeGuard[list[torch.Tensor]]:
    return isinstance(batch[0], torch.Tensor)


class VideoFeatureDataset(Dataset):
    """Wraps a list of pre-extracted (T_i, F) feature arrays and (T_i,) labels."""

    def __init__(
        self,
        features_list: list[np.ndarray] | list[torch.Tensor],
        labels_list: list[np.ndarray] | list[torch.Tensor] | None = None,
    ):
        self.features = [
            torch.as_tensor(features, dtype=torch.float32) for features in features_list
        ]
        self.labels = (
            [torch.as_tensor(y, dtype=torch.float32) for y in labels_list]
            if labels_list is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.features)

    def __getitem__(self, idx: int):
        if self.labels is not None:
            return self.features[idx], self.labels[idx]
        return self.features[idx]


def collate_padded(
    batch: TensorBatch,
):
    """Pads variable-length videos to the max length in the batch."""
    if not batch:
        raise ValueError("Cannot collate an empty batch.")
    if _is_labeled_batch(batch):
        xs = [x for x, _ in batch]
        ys = [y for _, y in batch]
        lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
        x_pad = pad_sequence(xs, batch_first=True, padding_value=0.0)
        y_pad = pad_sequence(ys, batch_first=True, padding_value=0.0)
        mask = torch.arange(x_pad.size(1)).unsqueeze(0) < lengths.unsqueeze(1)
        return x_pad, y_pad, mask
    elif _is_unlabeled_batch(batch):
        xs = batch
        lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
        x_pad = pad_sequence(xs, batch_first=True, padding_value=0.0)
        mask = torch.arange(x_pad.size(1)).unsqueeze(0) < lengths.unsqueeze(1)
        return x_pad, mask
    raise TypeError("Batch items must be tensors or (feature, label) tensor pairs.")
