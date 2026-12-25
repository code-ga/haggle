import csv
import json

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.decomposition import PCA

from modules.data import load_train, shrink
from modules.features import change
from modules.scoring import f1
from modules.stretches import VideoRecord, stretches

test = np.load("test/embeddings.npz")
videos = list(csv.DictReader(open("test/videos.csv")))
test_ground_truth:list[VideoRecord] = json.load(open("test/segments_gt.json"))
actual_by_id = {
    v["id"]: v["segments"]
    for v in test_ground_truth
}

actuals = []
preds = []
durations = []
# The demo run's videos are also in train. Leave them out, so the demo score is honest.
_, xs, ys = load_train(skip={row["id"] for row in videos})
pca = PCA(16, whiten=True, random_state=42).fit(np.concatenate(xs)[::100])
x, y = shrink(np.concatenate([np.hstack([change(x), pca.transform(x)]) for x in xs]), np.concatenate(ys))
model = LGBMClassifier(n_estimators=520, learning_rate=0.05, verbose=-1).fit(x, y)

with open("predictions.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["id", "start", "end"])
    for row in videos:
        vid = row["id"]
        duration = float(row["duration"])
        seconds = test[row["id"]].astype(np.float32)
        video_preds = []
        if len(seconds):  # a video without frames gets no rows
            chance = model.predict_proba(np.hstack([change(seconds), pca.transform(seconds)]))[:, 1]
            for start, end in stretches(chance, threshold=0.6, width=5, min_seconds=3):
                clipped_end = min(end, duration)
                video_preds.append([start, clipped_end])
                out.writerow([vid, start, clipped_end])
        if vid in actual_by_id:
            actuals.append(actual_by_id[vid])
            preds.append(video_preds)
            durations.append(duration)


if actuals:
    print(f"Demo F1 ({len(actuals)} videos): {f1(actuals, preds, durations):.3f}")