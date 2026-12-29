import numpy as np
import torch

from modules.features import extract_features


@torch.no_grad()
def predict_video(
    model, pca, scaler, embeddings: np.ndarray, clip_prompts=None, device="cpu"
) -> np.ndarray:
    feats = extract_features(pca, embeddings, clip_prompts)
    feats = scaler.transform(feats).astype(np.float32)
    x = torch.from_numpy(feats).unsqueeze(0).to(device)  # (1, T, F)
    probs = torch.sigmoid(model(x)).squeeze(0).cpu().numpy()
    return probs  # shape (T,), probability per second
