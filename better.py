import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

from cv import people, score, videos, xs, ys
from modules.data import shrink


def out_of_fold(tables, make_model):
    """Like cv.py's out_of_fold_chances, for any features: one table per video, one row per second."""
    chances = [None] * len(videos)
    for train, valid in GroupKFold(5).split(np.arange(len(videos)), groups=people):
        x, y = shrink(np.concatenate([tables[i] for i in train]), np.concatenate([ys[i] for i in train]))
        model = make_model().fit(x, y)
        for i in valid:
            chances[i] = model.predict_proba(tables[i])[:, 1]
    return chances


def boost():
    return LGBMClassifier(n_estimators=200, learning_rate=0.05, verbose=-1)  # LightGBM is already in the box