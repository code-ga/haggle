from pathlib import Path

import joblib
import numpy as np
from lightgbm import LGBMClassifier
from numpy.typing import NDArray
from sklearn.decomposition import PCA
from sklearn.utils.validation import check_is_fitted

from modules.data import Int1D
from modules.features import extract_features
from tools.build_clip_prompt import build_clip_prompt_embeddings

PCA_COMPONENTS = 16
PCA_STRIDE = 100
PCA_SEED = 42

default_pca = PCA(
    n_components=PCA_COMPONENTS,
    whiten=True,
    random_state=PCA_SEED,
)
default_model = LGBMClassifier(n_estimators=950, learning_rate=0.05, verbose=-1)

class BaseModel:
    def __init__(
        self,
        model=default_model,
        pca=default_pca,
        prompt_embeddings_dir: str | Path = "weights/prompts.npy",
    ) -> None:
        self.model = model
        self.pca = pca
        p = Path(prompt_embeddings_dir)
        if p.exists():
            self.clip_prompts = np.load(p)
        else:
            embedding, _, _ = build_clip_prompt_embeddings()
            self.clip_prompts = embedding

    def save_model(self, path: str | Path):
        folder = Path(path)
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "prompts.npy", self.clip_prompts)
        return joblib.dump(self, folder / "model.joblib")

    @staticmethod
    def load_model(path: str | Path) -> "BaseModel":
        p = Path(path)
        if p.is_dir():
            model = joblib.load(p / "model.joblib")
            if (
                getattr(model, "clip_prompts", None) is None
                and (p / "prompts.npy").exists()
            ):
                model.clip_prompts = np.load(p / "prompts.npy")
            return model
        return joblib.load(p)

    def build_tables(self, xs: list[NDArray[np.float32]]):
        check_is_fitted(self.pca)
        return [
            extract_features(self.pca, x, self.clip_prompts)
            if len(x)
            else np.zeros((0, 0), dtype=np.float32)
            for x in xs
        ]

    def init_pca(self, xs: list[NDArray[np.float32]]):
        """Fit PCA on the concatenated embeddings of all videos."""
        all_embeddings = np.concatenate(xs)
        self.pca = self.pca.fit(all_embeddings)

    def fit(self, x: NDArray[np.float32], y: Int1D):
        self.model.fit(x, y)
        return self

    def check_pca_fitted(self):
        """Check if PCA is fitted."""
        try:
            check_is_fitted(self.pca)
            return True
        except Exception:
            return False

    # Need to implement predict_proba for Runner to call it
    def predict_proba(self, x: NDArray[np.float32]):
        """Return the predicted probabilities for the positive class."""
        return self.model.predict_proba(x)
