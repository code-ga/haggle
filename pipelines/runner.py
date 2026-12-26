# pipeline/runner.py
import copy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import GroupKFold

from modules.data import Int1D, shrink
from modules.models import BaseModel
from modules.scoring import f1
from modules.stretches import stretches


@dataclass(frozen=True)
class PostSpec:
    threshold: float = 0.6
    width: int = 5
    min_seconds: int = 3
    max_gap: int = 0


class Runner:
    def __init__(self, model: type[BaseModel]):
        self.model_factory = model

    @staticmethod
    def save_model(model: BaseModel, path: str | Path):
        # joblib.dump(model, path)
        return model.save_model(path)

    @staticmethod
    def load_model(path: str | Path) -> BaseModel:
        return BaseModel.load_model(path)

    @staticmethod
    def positive_chances(model: BaseModel, table: NDArray) -> NDArray[np.float32]:
        """Convert model probabilities to a dense one-dimensional array."""
        probabilities = model.predict_proba(table)
        to_array = getattr(probabilities, "toarray", None)
        if callable(to_array):
            probabilities = to_array()
        probabilities = np.asarray(probabilities)
        if probabilities.ndim == 1:
            return np.asarray(probabilities, dtype=np.float32)
        return np.asarray(probabilities[:, 1], dtype=np.float32).ravel()

    def fit_full(self, xs: list[NDArray[np.float32]], ys: list[Int1D], save_path=None):
        model = self.model_factory()
        model.init_pca(xs)
        tables = model.build_tables(xs)
        valid = [(t, y) for t, y in zip(tables, ys) if len(t)]
        x, y = shrink(
            np.concatenate([t for t, _ in valid]),
            np.concatenate([y for _, y in valid]),
        )
        model = model.fit(x, y)
        if save_path:
            self.save_model(model, save_path)
        return model

    def out_of_fold_chances(
        self,
        xs: list[NDArray[np.float32]],
        ys: list[Int1D],
        people: NDArray,
        n_splits=5,
    ):
        model = self.model_factory()
        model.init_pca(xs)
        tables = model.build_tables(xs)
        chances = [None] * len(xs)
        gkf = GroupKFold(n_splits=n_splits)
        for tr, va in gkf.split(np.arange(len(xs)), groups=people):
            tr_valid = [i for i in tr if len(tables[i])]
            x, y = shrink(
                np.concatenate([tables[i] for i in tr_valid]),
                np.concatenate([ys[i] for i in tr_valid]),
            )
            model = copy.deepcopy(model)
            model.model = model.model.__class__(**model.model.get_params())
            model = model.fit(x, y)
            for i in va:
                if len(tables[i]):
                    chances[i] = self.positive_chances(model, tables[i])
                else:
                    chances[i] = np.zeros(0, dtype=np.float32)
        return chances

    def predict_chances(self, xs: list[NDArray[np.float32]], model: BaseModel):
        tables = model.build_tables(xs)
        out = []
        for t in tables:
            if len(t):
                out.append(self.positive_chances(model, t))
            else:
                out.append(np.zeros(0, dtype=np.float32))
        return out

    @staticmethod
    def score_chances(chances, videos, **settings):
        actual = [v["segments"] for v in videos]
        durations = [float(v["duration"]) for v in videos]
        predicted = [
            stretches(c, **settings) if (c is not None and len(c)) else []
            for c in chances
        ]
        return f1(actual, predicted, durations)

    @classmethod
    def sweep(cls, chances, videos, grid):
        """grid: list[dict], vd [{'threshold': t, 'width': 5, 'min_seconds': 3} ...]"""
        rows = []
        for cfg in grid:
            s = cls.score_chances(chances, videos, **cfg)
            rows.append((s, cfg))
        rows.sort(key=lambda r: r[0], reverse=True)
        return rows
