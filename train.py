import csv

import numpy as np
from lightgbm import LGBMClassifier

from modules.data import load_train, shrink
from modules.features import change
from modules.stretches import stretches

PRODUCTION=False

test = np.load("test/embeddings.npz")
videos = list(csv.DictReader(open("test/videos.csv")))

# The demo run's videos are also in train. Leave them out, so the demo score is honest.
skip_list = {row["id"] for row in videos} if not PRODUCTION else {}
_, xs, ys = load_train(skip=skip_list, avoid_person_in_skip=True)
# x, y = shrink(np.concatenate([change(x) for x in xs]), np.concatenate(ys))
# model = LGBMClassifier(n_estimators=200, learning_rate=0.05, verbose=-1).fit(x, y)

# with open("predictions.csv", "w", newline="") as f:
#     out = csv.writer(f)
#     out.writerow(["id", "start", "end"])
#     for row in videos:
#         seconds = test[row["id"]].astype(np.float32)
#         if len(seconds):  # a video without frames gets no rows
#             chance = model.predict_proba(change(seconds))[:, 1]
#             for start, end in stretches(chance, threshold=0.6, width=5, min_seconds=3):
#                 out.writerow([row["id"], start, min(end, float(row["duration"]))])