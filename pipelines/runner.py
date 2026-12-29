# pipeline/runner.py
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import GroupKFold

from modules.data import Int1D, VideoRecord
from modules.models import make_cnn1d
from modules.scoring import f1
from modules.stretches import stretches
from modules.typing import BaseModel


@dataclass(frozen=True)
class PostSpec:
    threshold: float = 0.6
    width: int = 5
    min_seconds: int = 3
    max_gap: int = 0


class Runner:
    def __init__(self):
        pass

    @staticmethod
    def save_model(model: BaseModel, path: str | Path):
        # joblib.dump(model, path)
        return model.save(path)

    @staticmethod
    def load_cnn1d_model(path: str | Path) -> BaseModel:
        model = make_cnn1d()
        return model.load(path)

    def fit_full(
        self,
        xs: list[NDArray[np.float32]],
        ys: list[Int1D],
        make_model: Callable[[], BaseModel],
        save_path=None,
    ):
        model = make_model()
        model.fit(xs, ys)
        if save_path:
            self.save_model(model, save_path)
        return model

    @staticmethod
    def out_of_fold_seq(
        raw_xs: Sequence[NDArray[np.float32]],
        ys: Sequence[NDArray[np.int64]],
        groups: Sequence[str] | Sequence[int],
        make_model: Callable[[], BaseModel],
        n_splits: int = 5,
    ) -> list[NDArray[np.float32]]:
        """Run GroupKFold CV while keeping each video intact for sequence models."""
        n_videos = len(raw_xs)
        chances: list[NDArray[np.float32]] = [
            np.empty(0, dtype=np.float32) for _ in range(n_videos)
        ]
        gkf = GroupKFold(n_splits=n_splits)

        for fold, (train_idx, valid_idx) in enumerate(
            gkf.split(np.arange(n_videos), groups=groups), start=1
        ):
            model = make_model().fit(
                [raw_xs[i] for i in train_idx],
                [ys[i] for i in train_idx],
            )
            print(
                f"OOF fold {fold}/{n_splits}: "
                f"train_videos={len(train_idx)} valid_videos={len(valid_idx)} "
                f"metadata={model.get_meta_data()}"
            )
            preds = model.predict_chances([raw_xs[i] for i in valid_idx])
            for i, p in zip(valid_idx, preds):
                chances[i] = p

        return chances

    def predict_chances(self, xs: list[NDArray[np.float32]], model: BaseModel):
        return model.predict_chances(xs)

    @staticmethod
    def score_chances(chances: list[np.ndarray], videos: list[VideoRecord], **settings):
        actual = [v["segments"] for v in videos]
        durations = [float(v["duration"]) for v in videos]
        predicted = [
            stretches(c, **settings) if (c is not None and len(c)) else []
            for c in chances
        ]
        return f1(actual, predicted, durations)

    @classmethod
    def sweep(
        cls, chances: list[np.ndarray], videos: list[VideoRecord], grid: list[dict]
    ):
        """grid: list[dict], vd [{'threshold': t, 'width': 5, 'min_seconds': 3} ...]"""
        rows = []
        for cfg in grid:
            s = cls.score_chances(chances, videos, **cfg)
            rows.append((s, cfg))
        rows.sort(key=lambda r: r[0], reverse=True)
        return rows
