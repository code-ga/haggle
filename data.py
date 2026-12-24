import json
import numpy as np

def labels(video, seconds):
    y = np.zeros(seconds, dtype=int)
    for start, end in video["segments"]:
        y[int(start):int(np.ceil(end))] = 1
    return y

def load_train(skip=()):
    """Every train video that has frames: its info, its embeddings and its 0/1 labels."""
    embeddings = np.load("train/embeddings.npz")
    videos, xs, ys = [], [], []
    for video in json.load(open("train/train.json")):
        x = embeddings[video["id"]]
        if len(x) and video["id"] not in skip:  # a video ffmpeg couldn't read has no rows
            videos.append(video)
            xs.append(x.astype(np.float32))
            ys.append(labels(video, len(x)))
    return videos, xs, ys

# Deprecated: We migrate to ltsm architecture so we might dont try to balance dataset
def shrink(x, y):
    """Every unfocused second plus three times as many focused ones, picked at random."""
    rng = np.random.default_rng(0)
    unfocused = np.flatnonzero(y == 1)
    focused = rng.choice(np.flatnonzero(y == 0), 3 * len(unfocused), replace=False)
    keep = np.concatenate([unfocused, focused])
    return x[keep], y[keep]