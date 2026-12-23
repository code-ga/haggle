import csv

import numpy as np
from sklearn.linear_model import LogisticRegression

from data import load_train, shrink

THRESHOLD = 0.4  # a second with a higher chance counts as unfocused
MIN_SECONDS = 3  # drop stretches shorter than this


def stretches(chance):
    """Runs of seconds above THRESHOLD, as (start, end) pairs."""
    found, start = [], None
    for k, c in enumerate(list(chance) + [0]):  # the extra 0 closes a run at the very end
        if c > THRESHOLD and start is None:
            start = k
        elif c <= THRESHOLD and start is not None:
            if k - start >= MIN_SECONDS:
                found.append((start, k))
            start = None
    return found


test = np.load("test/embeddings.npz")
videos = list(csv.DictReader(open("test/videos.csv")))

# The demo run's videos are also in train. Leave them out, so the demo score is honest.
_, xs, ys = load_train(skip={row["id"] for row in videos})
x, y = shrink(np.concatenate(xs), np.concatenate(ys))
model = LogisticRegression(max_iter=300).fit(x, y)

with open("predictions.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["id", "start", "end"])
    for row in videos:
        seconds = test[row["id"]].astype(np.float32)
        if len(seconds):  # a video without frames gets no rows
            for start, end in stretches(model.predict_proba(seconds)[:, 1]):
                out.writerow([row["id"], start, min(end, float(row["duration"]))])