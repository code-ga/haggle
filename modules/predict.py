import numpy as np
import torch

from modules.features import extract_features_tensor


@torch.no_grad()
def predict_video(
    model,
    pca,
    scaler,
    embeddings: np.ndarray,
    clip_prompts: list[torch.Tensor | np.ndarray] | None = None,
    device: str = "cpu",
) -> np.ndarray:
    model.eval()
    tensor = torch.as_tensor(embeddings, dtype=torch.float32, device=device)
    pca_mean = torch.as_tensor(pca.mean_, dtype=torch.float32, device=device)
    pca_components = torch.as_tensor(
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
    feats = extract_features_tensor(tensor, pca_mean, pca_components, prompts)
    scaler_mean = torch.as_tensor(scaler.mean_, dtype=torch.float32, device=device)
    scaler_scale = torch.as_tensor(scaler.scale_, dtype=torch.float32, device=device)
    x = ((feats - scaler_mean) / scaler_scale).unsqueeze(0)
    probs = torch.sigmoid(model(x)).squeeze(0).cpu().numpy()
    return probs  # shape (T,), probability per second
