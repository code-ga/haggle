import numpy as np
import torch
import torch.nn as nn
from data import load_train
from dataset import VideoFeatureDataset, collate_padded
from models import Slacking1DCNN
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

from modules.features import extract_features


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor,
) -> torch.Tensor:
    loss = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    return (loss * mask).sum() / mask.sum().clamp(min=1)


def train_model(
    pca_components: int = 64,
    clip_prompts: np.ndarray | None = None,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    val_ratio: float = 0.2,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    # 1. Load data using your existing data.py
    videos, xs, ys = load_train()

    # Video-level train/val split (never split frames from the same video!)
    rng = np.random.default_rng(42)
    idx = rng.permutation(len(xs))
    split = int(len(xs) * (1 - val_ratio))
    tr_idx, va_idx = idx[:split], idx[split:]

    xs_tr = [xs[i] for i in tr_idx]
    ys_tr = [ys[i] for i in tr_idx]
    xs_va = [xs[i] for i in va_idx]
    ys_va = [ys[i] for i in va_idx]

    # 2. Fit PCA only on training embeddings
    pca = PCA(n_components=pca_components, random_state=42)
    pca.fit(np.concatenate(xs_tr, axis=0))

    # 3. Extract features using your function
    feats_tr = [extract_features(pca, x, clip_prompts) for x in xs_tr]
    feats_va = [extract_features(pca, x, clip_prompts) for x in xs_va]

    # 4. Standardize features (important for 1D CNN stability)
    scaler = StandardScaler()
    scaler.fit(np.concatenate(feats_tr, axis=0))
    feats_tr = [scaler.transform(f).astype(np.float32) for f in feats_tr]
    feats_va = [scaler.transform(f).astype(np.float32) for f in feats_va]

    # 5. Compute pos_weight from training labels (~19.9 for 4.8% positive rate)
    y_tr_all = np.concatenate(ys_tr)
    pos_rate = float(y_tr_all.mean())
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-6)], device=device)
    print(
        f"Features dim: {feats_tr[0].shape[1]} | pos_rate: {pos_rate:.4f} | pos_weight: {pos_weight.item():.2f}"
    )

    # 6. Build DataLoaders
    train_loader = DataLoader(
        VideoFeatureDataset(feats_tr, ys_tr),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_padded,
    )
    val_loader = DataLoader(
        VideoFeatureDataset(feats_va, ys_va),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_padded,
    )

    # 7. Init model & optimizer
    model = Slacking1DCNN(
        in_features=feats_tr[0].shape[1], hidden_dim=128, dropout=0.25
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    # 8. Training loop
    best_val_loss = float("inf")
    for epoch in range(1, epochs + 1):
        model.train()
        tr_loss = 0.0
        for x_pad, y_pad, mask in train_loader:
            x_pad, y_pad, mask = x_pad.to(device), y_pad.to(device), mask.to(device)
            optimizer.zero_grad()
            logits = model(x_pad)
            loss = masked_bce_loss(logits, y_pad, mask, pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tr_loss += loss.item()
        scheduler.step()

        model.eval()
        va_loss = 0.0
        with torch.no_grad():
            for x_pad, y_pad, mask in val_loader:
                x_pad, y_pad, mask = x_pad.to(device), y_pad.to(device), mask.to(device)
                logits = model(x_pad)
                va_loss += masked_bce_loss(logits, y_pad, mask, pos_weight).item()

        tr_loss /= len(train_loader)
        va_loss /= len(val_loader)
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss: {tr_loss:.4f} | val_loss: {va_loss:.4f}"
        )

        if va_loss < best_val_loss:
            best_val_loss = va_loss
            torch.save(
                {
                    "model_state": model.state_dict(),
                    "pca": pca,
                    "scaler": scaler,
                    "in_features": feats_tr[0].shape[1],
                },
                "slacking_1dcnn.pt",
            )

    return model, pca, scaler
