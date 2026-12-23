Your first Week 2 ship
One small model, one file, one ship. You can have a scored ship today, then use the other guides to beat it. This one trains a logistic regression on the embeddings: it takes under a minute and needs no GPU and no video.

You need the train/ folder and data.py from What's an embedding?. The libraries are already in the box, so you need no requirements.txt.

The repo
my-ship/
  predict.py
  data.py
  README.md
  .gitignore
.gitignore:

train/
test/
predictions.csv
data.py: add shrink
About 1 second in 20 is unfocused. If the model sees them all, it learns to say "focused" every time. So shrink keeps every unfocused second and only three focused ones for each. Add it to the end of data.py:

def shrink(x, y):
    """Every unfocused second plus three times as many focused ones, picked at random."""
    rng = np.random.default_rng(0)
    unfocused = np.flatnonzero(y == 1)
    focused = rng.choice(np.flatnonzero(y == 0), 3 * len(unfocused), replace=False)
    keep = np.concatenate([unfocused, focused])
    return x[keep], y[keep]
predict.py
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
How it works, top to bottom:

load_train gives one row per second, with its 0 or 1, and shrink evens them out.
The model gives each test second a chance of being unfocused.
stretches turns runs of high-chance seconds into (start, end), which is what predictions.csv holds. The next guide, From seconds to stretches, explains why and how to tune it.
Try it on your laptop
The box gives your code a test/ folder. Make a small one from 100 train videos. Run this once as make_test.py, and don't commit it:

import csv
import json
import os

import numpy as np

os.makedirs("test", exist_ok=True)
videos = json.load(open("train/train.json"))[:100]  # any 100 train videos will do
embeddings = np.load("train/embeddings.npz")

np.savez("test/embeddings.npz", **{v["id"]: embeddings[v["id"]] for v in videos})
with open("test/videos.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["id", "duration", "frames"])
    for v in videos:
        out.writerow([v["id"], v["duration"], len(embeddings[v["id"]])])
Run python make_test.py, then python predict.py. It takes about 15 seconds, and predictions.csv has rows like this:

id,start,end
3ab3f9e1,8,11
580e0de5,25,28
Few rows are normal: unfocused time is rare. It's the same file the box reads. To see how good it is, score it: From seconds to stretches shows how, and a fair score for this model is about 0.34. Flagging every second scores about 0.08.

README.md
Say what it does and how to run it. Four lines are enough:

# Caught Slacking: logistic regression

Predicts unfocused seconds from the CLIP embeddings with a logistic regression,
then joins runs of high-chance seconds into stretches.

Run: `python predict.py` (needs `train/` and `test/` next to it).
Ship
Make a public GitHub repo and push (how). Commit every 30 minutes or so while you work.
Open the Ship tab. Connect Hackatime and pick your project: your first ship each week needs at least 30 minutes tracked. Your first ship explains all four things a ship needs.
Press the button. We install, then run predict.py twice: on 20 public videos (10 minutes), then on the hidden ones (60 minutes). The first run's score is only 20 videos, so it jumps around. Don't tune to it.
You get a Slack DM when it's scored.
What the box gives your code, and its time limits, is in Ship Caught Slacking. Next, make it better: Beat the baseline.