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
from modules.features import extract_features_tensor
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
        clip_prompts: list[torch.Tensor] | list[np.ndarray] | None = None,
        hidden_dim: int = 128,
        epochs: int = 20,
        batch_size: int = 16,
        lr: float = 1e-3,
        device: str | None = None,
    ):
        self.pca_components = pca_components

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
        self.clip_prompts: list[torch.Tensor] | None = [
            (
                clip_prompt.to(device=self.device, dtype=torch.float32)
                if isinstance(clip_prompt, torch.Tensor)
                else torch.as_tensor(
                    clip_prompt, dtype=torch.float32, device=self.device
                )
            )
            for clip_prompt in (clip_prompts if clip_prompts is not None else [])
        ]

        self.pca: PCA | None = None
        self.scaler: StandardScaler | None = None
        self.model: Slacking1DCNN | None = None
        self.in_features: int | None = None
        self.loss_history: list[float] = []
        self.train_videos = 0
        self.train_frames = 0
        self.positive_rate: float | None = None

    def fit(self, xs_train: list[np.ndarray], ys_train: list[np.ndarray]):
        valid = [(x, y) for x, y in zip(xs_train, ys_train) if len(x) > 0]
        xs_train = [x for x, _ in valid]
        ys_train = [y for _, y in valid]
        self.train_videos = len(xs_train)
        self.train_frames = sum(len(x) for x in xs_train)
        self.loss_history = []

        # 1. Fit PCA strictly on this fold's training embeddings
        all_emb = np.concatenate(xs_train, axis=0)
        self.pca = PCA(n_components=self.pca_components, random_state=42)
        self.pca.fit(all_emb[::10] if len(all_emb) > 10000 else all_emb)

        pca_mean = torch.as_tensor(
            self.pca.mean_, dtype=torch.float32, device=self.device
        )
        pca_components = torch.as_tensor(
            self.pca.components_, dtype=torch.float32, device=self.device
        )

        # 2. Extract features and keep them on the training device across epochs.
        feats = [
            extract_features_tensor(
                torch.as_tensor(x, dtype=torch.float32, device=self.device),
                pca_mean,
                pca_components,
                self.clip_prompts,
            )
            for x in xs_train
        ]

        # 3. Standardize strictly on this fold's training features
        self.scaler = StandardScaler()
        self.scaler.fit(
            np.concatenate([features.cpu().numpy() for features in feats], axis=0)
        )
        scaler_mean = torch.as_tensor(
            self.scaler.mean_, dtype=torch.float32, device=self.device
        )
        scaler_scale = torch.as_tensor(
            self.scaler.scale_, dtype=torch.float32, device=self.device
        )
        feats = [(features - scaler_mean) / scaler_scale for features in feats]

        # 4. Handle class imbalance without dropping seconds
        y_all = np.concatenate(ys_train)
        pos_rate = float(y_all.mean())
        self.positive_rate = pos_rate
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
        model = Slacking1DCNN(in_features=self.in_features, hidden_dim=self.hidden_dim)
        optimizer = torch.optim.AdamW(model.parameters(), lr=self.lr, weight_decay=1e-4)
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
            epoch_loss = torch.zeros((), device=self.device)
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
                epoch_loss += loss.detach()
            scheduler.step()
            self.loss_history.append(float((epoch_loss / len(loader)).item()))

        return self

    def get_meta_data(self) -> dict[str, object]:
        """Return model configuration and the latest fit's summary metrics."""
        return {
            "model": "Slacking1DCNN" if self.model is not None else "unfitted",
            "device": self.device,
            "pca_components": self.pca_components,
            "hidden_dim": self.hidden_dim,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.lr,
            "train_videos": self.train_videos,
            "train_frames": self.train_frames,
            "positive_rate": self.positive_rate,
            "loss_history": self.loss_history.copy(),
            "final_loss": self.loss_history[-1] if self.loss_history else None,
        }

    @torch.no_grad()
    def predict_chances(self, xs_valid: list[np.ndarray]) -> list[np.ndarray]:
        model, pca, scaler = self.model, self.pca, self.scaler
        if model is None or pca is None or scaler is None:
            raise RuntimeError("Model is not fitted or loaded yet.")
        model.eval()
        pca_mean = torch.as_tensor(pca.mean_, dtype=torch.float32, device=self.device)
        pca_components = torch.as_tensor(
            pca.components_, dtype=torch.float32, device=self.device
        )
        scaler_mean = torch.as_tensor(
            scaler.mean_, dtype=torch.float32, device=self.device
        )
        scaler_scale = torch.as_tensor(
            scaler.scale_, dtype=torch.float32, device=self.device
        )
        clip_prompts = self.clip_prompts
        chances = []
        for x in xs_valid:
            if len(x) == 0:
                chances.append(np.zeros(0, dtype=np.float32))
                continue
            features = extract_features_tensor(
                torch.as_tensor(x, dtype=torch.float32, device=self.device),
                pca_mean,
                pca_components,
                clip_prompts,
            )
            tensor = ((features - scaler_mean) / scaler_scale).unsqueeze(0)
            autocast = (
                self.accelerator.autocast()
                if self.accelerator is not None
                else nullcontext()
            )
            with autocast:
                probs = torch.sigmoid(model(tensor)).squeeze(0).float().cpu().numpy()
            chances.append(probs.astype(np.float32))
        return chances

    def save(self, path: str | Path) -> tuple[Self, Path]:
        """Save model weights, PCA, scaler, and config into one checkpoint."""
        # path is directory or file path. If directory, save as "cnn1d_adapter.pt".
        if isinstance(path, str):
            path = Path(path)
        if path.is_dir():
            path = path / "cnn1d_adapter.pt"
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
        # path is directory or file path. If directory, load "cnn1d_adapter.pt".
        if isinstance(path, str):
            path = Path(path)
        if path.is_dir():
            path = path / "cnn1d_adapter.pt"
        if not path.is_file():
            raise FileNotFoundError(f"Checkpoint file not found: {path}")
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


def make_cnn1d() -> CNN1DAdapter:
    """Create the shared CNN configuration used by the command-line workflows."""
    prompt_path = (
        Path(__file__).resolve().parent.parent / "weights" / "model" / "prompt.pt"
    )
    if prompt_path.is_file():
        clip_prompts = torch.load(prompt_path, map_location="cpu", weights_only=True)
    else:
        from tools.build_clip_prompt import build_clip_prompt_embeddings

        clip_prompts, _, _ = build_clip_prompt_embeddings()
        prompt_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(clip_prompts, prompt_path)

    return CNN1DAdapter(pca_components=16, clip_prompts=clip_prompts, epochs=20)
