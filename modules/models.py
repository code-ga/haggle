from contextlib import nullcontext
from importlib import import_module
from pathlib import Path
from typing import Self

import numpy as np
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader

from modules.dataset import VideoFeatureDataset, collate_padded
from modules.features import extract_features
from modules.model import Slacking1DCNN
from modules.typing import BaseModel


def _create_accelerator():
    try:
        accelerate = import_module("accelerate")
    except ModuleNotFoundError as error:
        if error.name != "accelerate":
            raise
        return None

    mixed_precision = "no"
    if torch.cuda.is_available():
        mixed_precision = "bf16" if torch.cuda.is_bf16_supported() else "fp16"
    accelerator = accelerate.Accelerator(mixed_precision=mixed_precision)
    print(f"Using Accelerate ({accelerator.device}, {mixed_precision})")
    return accelerator


class CNN1DAdapter(BaseModel):
    def __init__(
        self,
        pca_components: int = 16,
        clip_prompts: np.ndarray | None = None,
        hidden_dim: int = 128,
        epochs: int = 20,
        batch_size: int = 16,
        lr: float = 1e-3,
        device: str | None = None,
    ):
        self.pca_components = pca_components
        self.clip_prompts = clip_prompts
        self.hidden_dim = hidden_dim
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.accelerator = _create_accelerator() if device is None else None
        self.device = (
            str(self.accelerator.device)
            if self.accelerator is not None
            else device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        self.pca: PCA | None = None
        self.scaler: StandardScaler | None = None
        self.model: Slacking1DCNN | None = None
        self.in_features: int | None = None

    def fit(self, xs_train: list[np.ndarray], ys_train: list[np.ndarray]):
        valid = [(x, y) for x, y in zip(xs_train, ys_train) if len(x) > 0]
        xs_train = [x for x, _ in valid]
        ys_train = [y for _, y in valid]

        # 1. Fit PCA strictly on this fold's training embeddings
        all_emb = np.concatenate(xs_train, axis=0)
        self.pca = PCA(n_components=self.pca_components, random_state=42)
        self.pca.fit(all_emb[::10] if len(all_emb) > 10000 else all_emb)

        # 2. Extract features
        feats = [extract_features(self.pca, x, self.clip_prompts) for x in xs_train]

        # 3. Standardize strictly on this fold's training features
        self.scaler = StandardScaler()
        self.scaler.fit(np.concatenate(feats, axis=0))
        feats = [self.scaler.transform(f).astype(np.float32) for f in feats]

        # 4. Handle class imbalance without dropping seconds
        y_all = np.concatenate(ys_train)
        pos_rate = float(y_all.mean())
        pos_weight = torch.tensor(
            [(1.0 - pos_rate) / max(pos_rate, 1e-6)], device=self.device
        )

        loader = DataLoader(
            VideoFeatureDataset(feats, ys_train),
            batch_size=self.batch_size,
            shuffle=True,
            collate_fn=collate_padded,
        )

        self.in_features = int(feats[0].shape[1])
        model = Slacking1DCNN(
            in_features=self.in_features, hidden_dim=self.hidden_dim
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=self.lr, weight_decay=1e-4
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs
        )
        if self.accelerator is not None:
            model, optimizer, loader, scheduler = self.accelerator.prepare(
                model, optimizer, loader, scheduler
            )
        else:
            model = model.to(self.device)
        self.model = model

        model.train()
        for _ in range(self.epochs):
            for x_pad, y_pad, mask in loader:
                x_pad = x_pad.to(self.device)
                y_pad = y_pad.to(self.device)
                mask = mask.to(self.device)
                optimizer.zero_grad()
                autocast = (
                    self.accelerator.autocast()
                    if self.accelerator is not None
                    else nullcontext()
                )
                with autocast:
                    logits = model(x_pad)
                    loss = nn.functional.binary_cross_entropy_with_logits(
                        logits, y_pad, pos_weight=pos_weight, reduction="none"
                    )
                    loss = (loss * mask).sum() / mask.sum().clamp(min=1)
                if self.accelerator is not None:
                    self.accelerator.backward(loss)
                    self.accelerator.clip_grad_norm_(model.parameters(), 1.0)
                else:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

        return self

    @torch.no_grad()
    def predict_chances(self, xs_valid: list[np.ndarray]) -> list[np.ndarray]:
        model, pca, scaler = self.model, self.pca, self.scaler
        if model is None or pca is None or scaler is None:
            raise RuntimeError("Model is not fitted or loaded yet.")
        model.eval()
        chances = []
        for x in xs_valid:
            if len(x) == 0:
                chances.append(np.zeros(0, dtype=np.float32))
                continue
            f = extract_features(pca, x, self.clip_prompts)
            f = scaler.transform(f).astype(np.float32)
            tensor = torch.from_numpy(f).unsqueeze(0).to(self.device)
            autocast = (
                self.accelerator.autocast()
                if self.accelerator is not None
                else nullcontext()
            )
            with autocast:
                probs = (
                    torch.sigmoid(model(tensor)).squeeze(0).float().cpu().numpy()
                )
            chances.append(probs.astype(np.float32))
        return chances

    def save(self, path: str | Path) -> tuple[Self, Path]:
        """Save model weights, PCA, scaler, and config into one checkpoint."""
        if self.model is None or self.pca is None or self.scaler is None:
            raise RuntimeError("Cannot save before fit() or load().")
        out_path = Path(path)
        if self.accelerator is not None:
            self.accelerator.wait_for_everyone()
            if not self.accelerator.is_main_process:
                return self, out_path
            model = self.accelerator.unwrap_model(self.model)
        else:
            model = self.model
        out_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state": model.state_dict(),
                "in_features": self.in_features,
                "hidden_dim": self.hidden_dim,
                "pca_components": self.pca_components,
                "clip_prompts": self.clip_prompts,
                "pca": self.pca,
                "scaler": self.scaler,
            },
            out_path,
        )
        return self, out_path

    def load(self, path: str | Path) -> Self:
        """Load checkpoint into this adapter and return self (runnable)."""
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        in_features = int(ckpt["in_features"])
        self.in_features = in_features
        self.hidden_dim = ckpt["hidden_dim"]
        self.pca_components = ckpt["pca_components"]
        self.clip_prompts = ckpt["clip_prompts"]
        self.pca = ckpt["pca"]
        self.scaler = ckpt["scaler"]

        model = Slacking1DCNN(in_features=in_features, hidden_dim=self.hidden_dim)
        model.load_state_dict(ckpt["model_state"])
        if self.accelerator is not None:
            model = self.accelerator.prepare(model)
        else:
            model = model.to(self.device)
        self.model = model
        model.eval()
        return self
