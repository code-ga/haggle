import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from modules.data import load_train, shrink
from modules.scoring import f1
from modules.stretches import stretches

videos, xs, ys = load_train()
people = np.array([v["person"] for v in videos])


def out_of_fold_chances():
    """A chance for every second of every video, from a model that never saw that video's person."""
    chances = [None] * len(videos)
    for train, valid in GroupKFold(5).split(np.arange(len(videos)), groups=people):
        x, y = shrink(np.concatenate([xs[i] for i in train]), np.concatenate([ys[i] for i in train]))
        model = LogisticRegression(max_iter=300).fit(x, y)
        for i in valid:
            chances[i] = model.predict_proba(xs[i])[:, 1]
    return chances


def score(chances, which=None, **settings):
    """F1 over the videos in `which` (all of them by default)."""
    which = range(len(videos)) if which is None else which
    actual = [videos[i]["segments"] for i in which]
    predicted = [stretches(chances[i], **settings) for i in which]
    return f1(actual, predicted, [videos[i]["duration"] for i in which])