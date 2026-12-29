import numpy as np
import torch
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence


class VideoFeatureDataset(Dataset):
    """Wraps a list of pre-extracted (T_i, F) feature arrays and (T_i,) labels."""

    def __init__(
        self,
        features_list: list[np.ndarray],
        labels_list: list[np.ndarray] | None = None,
    ):
        self.features = [torch.from_numpy(f).float() for f in features_list]
        self.labels = (
            [torch.from_numpy(y).float() for y in labels_list]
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
    batch: list[tuple[torch.Tensor, torch.Tensor]] | list[torch.Tensor],
):
    """Pads variable-length videos to the max length in the batch."""
    if isinstance(batch[0], tuple):
        xs, ys = zip(*batch)
        lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
        x_pad = pad_sequence(xs, batch_first=True, padding_value=0.0)
        y_pad = pad_sequence(ys, batch_first=True, padding_value=0.0)
        mask = torch.arange(x_pad.size(1)).unsqueeze(0) < lengths.unsqueeze(1)
        return x_pad, y_pad, mask
    else:
        xs = batch
        lengths = torch.tensor([len(x) for x in xs], dtype=torch.long)
        x_pad = pad_sequence(xs, batch_first=True, padding_value=0.0)
        mask = torch.arange(x_pad.size(1)).unsqueeze(0) < lengths.unsqueeze(1)
        return x_pad, mask
