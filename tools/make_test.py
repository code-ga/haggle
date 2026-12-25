import csv
import json
import os
from modules.data import VideoRecord

import numpy as np

os.makedirs("test", exist_ok=True)
videos: list[VideoRecord] = json.load(open("train/train.json"))[:100]  # any 100 train videos will do
embeddings = np.load("train/embeddings.npz")

np.savez("test/embeddings.npz", **{v["id"]: embeddings[v["id"]] for v in videos})
with open("test/videos.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["id", "duration", "frames"])
    for v in videos:
        out.writerow([v["id"], v["duration"], len(embeddings[v["id"]])])

with open("train/avoid.csv","w") as f:
    out = csv.writer(f)
    out.writerow(["id","person"])
    for v in videos:
        out.writerow([v["id"],v["person"]])