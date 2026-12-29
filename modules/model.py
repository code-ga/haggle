import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualConv1dBlock(nn.Module):
    """Dilated 1D Conv residual block preserving sequence length T."""

    def __init__(
        self,
        channels: int,
        kernel_size: int = 5,
        dilation: int = 1,
        dropout: float = 0.2,
    ):
        super().__init__()
        padding = (kernel_size - 1) * dilation // 2
        self.net = nn.Sequential(
            nn.Conv1d(
                channels, channels, kernel_size, padding=padding, dilation=dilation
            ),
            nn.BatchNorm1d(channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(
                channels, channels, kernel_size, padding=padding, dilation=dilation
            ),
            nn.BatchNorm1d(channels),
        )
        self.act = nn.GELU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.act(x + self.net(x)))


class Slacking1DCNN(nn.Module):
    """
    1D CNN for per-second binary classification.
    Input:  (batch, seq_len, in_features)
    Output: (batch, seq_len) raw logits
    """

    def __init__(self, in_features: int, hidden_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        # Stem projects feature vector per second to hidden_dim
        self.stem = nn.Sequential(
            nn.Conv1d(in_features, hidden_dim, kernel_size=1),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
        )
        # Multi-scale temporal blocks (dilations cover ~5s, ~13s, ~29s receptive field)
        self.blocks = nn.Sequential(
            ResidualConv1dBlock(hidden_dim, kernel_size=5, dilation=1, dropout=dropout),
            ResidualConv1dBlock(hidden_dim, kernel_size=5, dilation=2, dropout=dropout),
            ResidualConv1dBlock(hidden_dim, kernel_size=5, dilation=4, dropout=dropout),
        )
        # Per-second classification head
        self.head = nn.Sequential(
            nn.Conv1d(hidden_dim, hidden_dim // 2, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim // 2, 1, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, F) -> Conv1d expects (B, F, T)
        x = x.transpose(1, 2)
        x = self.stem(x)
        x = self.blocks(x)
        logits = self.head(x).squeeze(1)  # (B, T)
        return logits
