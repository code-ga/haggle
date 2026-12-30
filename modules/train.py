import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from modules.data import load_train
from modules.dataset import VideoFeatureDataset, collate_padded
from modules.features import extract_features_tensor
from modules.models import Slacking1DCNN

# def masked_bce_loss(
#     logits: torch.Tensor,
#     targets: torch.Tensor,
#     mask: torch.Tensor,
#     pos_weight: torch.Tensor,
# ) -> torch.Tensor:
#     loss = nn.functional.binary_cross_entropy_with_logits(
#         logits, targets, pos_weight=pos_weight, reduction="none"
#     )
#     return (loss * mask).sum() / mask.sum().clamp(min=1)


def masked_bce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    mask: torch.Tensor,
    pos_weight: torch.Tensor,
    dice_weight=0.5,
) -> torch.Tensor:
    bce = nn.functional.binary_cross_entropy_with_logits(
        logits, targets, pos_weight=pos_weight, reduction="none"
    )
    bce = (bce * mask).sum() / mask.sum().clamp(min=1)

    probs = torch.sigmoid(logits) * mask
    t = targets * mask
    intersection = (probs * t).sum()
    dice = 1.0 - (2.0 * intersection + 1e-6) / (probs.sum() + t.sum() + 1e-6)
    return (1.0 - dice_weight) * bce + dice_weight * dice


def train_model(
    pca_components: int = 64,
    clip_prompts: list[torch.Tensor | np.ndarray] | None = None,
    epochs: int = 20,
    batch_size: int = 16,
    lr: float = 1e-3,
    val_ratio: float = 0.2,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
):
    # 1. Load data using your existing data.py
    _, xs, ys = load_train()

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

    # 3. Extract features on the training device.
    pca_mean = torch.as_tensor(pca.mean_, dtype=torch.float32, device=device)
    pca_component_tensor = torch.as_tensor(
        pca.components_, dtype=torch.float32, device=device
    )
    prompts = (
        [
            torch.as_tensor(prompt, dtype=torch.float32, device=device)
            for prompt in clip_prompts
        ]
        if clip_prompts is not None
        else None
    )
    feats_tr = [
        extract_features_tensor(
            torch.as_tensor(x, dtype=torch.float32, device=device),
            pca_mean,
            pca_component_tensor,
            prompts,
        )
        for x in xs_tr
    ]
    feats_va = [
        extract_features_tensor(
            torch.as_tensor(x, dtype=torch.float32, device=device),
            pca_mean,
            pca_component_tensor,
            prompts,
        )
        for x in xs_va
    ]

    # 4. Standardize features (important for 1D CNN stability)
    scaler = StandardScaler()
    scaler.fit(np.concatenate([f.cpu().numpy() for f in feats_tr], axis=0))
    scaler_mean = torch.as_tensor(scaler.mean_, dtype=torch.float32, device=device)
    scaler_scale = torch.as_tensor(scaler.scale_, dtype=torch.float32, device=device)
    feats_tr = [(f - scaler_mean) / scaler_scale for f in feats_tr]
    feats_va = [(f - scaler_mean) / scaler_scale for f in feats_va]

    # 5. Compute pos_weight from training labels (~19.9 for 4.8% positive rate)
    y_tr_all = np.concatenate(ys_tr)
    pos_rate = float(y_tr_all.mean())
    pos_weight = torch.tensor([(1.0 - pos_rate) / max(pos_rate, 1e-6)], device=device)
    print(
        f"Features dim: {feats_tr[0].shape[1]} | pos_rate: {pos_rate:.4f} | pos_weight: {pos_weight.item():.2f}"
    )

    # 6. Build DataLoaders
    ys_tr_tensor = [
        torch.as_tensor(y, dtype=torch.float32, device=device) for y in ys_tr
    ]
    ys_va_tensor = [
        torch.as_tensor(y, dtype=torch.float32, device=device) for y in ys_va
    ]
    train_loader = DataLoader(
        VideoFeatureDataset(feats_tr, ys_tr_tensor),
        batch_size=batch_size,
        shuffle=True,
        collate_fn=collate_padded,
    )
    val_loader = DataLoader(
        VideoFeatureDataset(feats_va, ys_va_tensor),
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collate_padded,
    )

    # 7. Init model & optimizer
    model = Slacking1DCNN(
        in_features=feats_tr[0].shape[1], hidden_dim=128, dropout=0.35
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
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
