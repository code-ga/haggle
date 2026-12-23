Beat the baseline
The first ship scores about 0.34. This guide has the ideas that moved the score, in order of payoff, and the ones that didn't. Every score here is from the person-grouped test in From seconds to stretches, so you can run each one and get the same number.

Idea	Score
Flag every second	0.08
Logistic regression on the embeddings (first ship)	0.34
Gradient boosting on the embeddings	0.35
CLIP captions, no training at all	0.21
How much the screen changes, gradient boosting	0.59
...plus 16 numbers of what's on screen	0.59
Set up
Save the helper as better.py. It reuses cv.py, and it trains on any table with one row per second:

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.model_selection import GroupKFold

from cv import people, score, videos, xs, ys
from data import shrink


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
1. How much does the screen change?
Idle screens barely move. Busy ones change every second. The embeddings can tell you: compare each second with the ones around it (What's an embedding? shows the cosine). Save this as features.py:

import numpy as np


def change(x, lags=(1, 2, 3, 5, 10)):
    """How much the screen changes: each second against the one `lag` seconds before and after it (1 at the edges)."""
    columns = []
    for lag in lags:
        before_after = np.ones((len(x), 2), dtype=np.float32)
        if lag < len(x):
            same = (x[:-lag] * x[lag:]).sum(axis=1)  # second k against second k + lag
            before_after[lag:, 0] = same
            before_after[:-lag, 1] = same
        columns.append(before_after)
    return np.hstack(columns)
That's 10 numbers per second instead of 512. Train gradient boosting on them:

from better import *
from features import change

chances = out_of_fold([change(x) for x in xs], boost)
for threshold in (0.5, 0.6, 0.7):
    print(threshold, round(score(chances, threshold=threshold, width=5), 3))
0.5 0.573
0.6 0.588
0.7 0.588
0.34 to 0.59 from 10 columns. It takes about 20 seconds, and the score holds on both halves of the people (about 0.55 and 0.6), unlike the baseline's.

Two things to know:

Boosting matters. A logistic regression on the same 10 columns scores about 0.2: "very still" is a pattern a straight line can't draw, and trees can.
Pasting the neighbours' 512 numbers next to each second instead (1,536 columns) scores 0.33, a little worse than the first ship. More columns isn't more information.
The best threshold is higher than before (0.6, not 0.4): a stronger model needs less coaxing. Smoothing with width=5 helps a little now, as the last guide hinted.

2. What's on screen
change says how much the screen moves, not what it shows. Add a few numbers for that. PCA squeezes the 512 into 16 that keep most of what differs between seconds:

from sklearn.decomposition import PCA

pca = PCA(16, random_state=0).fit(np.concatenate(xs)[::10])  # every 10th second is plenty
tables = [np.hstack([change(x), pca.transform(x)]) for x in xs]
chances = out_of_fold(tables, boost)
print(round(score(chances, threshold=0.6, width=5), 3))
0.593
A small gain: 0.593 against 0.588, so don't count on it. In predict.py you would fit the PCA on the train embeddings each run.

3. Ask CLIP in words
The embeddings come from CLIP, a model that matches pictures to captions (how it works). So you can embed captions with its text side, and compare them with every second. Run this once on your laptop (pip install open_clip_torch) and save the result. The box has the same model, but you don't need it there:

import numpy as np
import open_clip
import torch

FOCUSED = ["a screenshot of a code editor", "a terminal window with text", "a screenshot of a programming tutorial",
           "a circuit board design", "a 3D model in CAD software"]
UNFOCUSED = ["a person looking at their phone", "a screenshot of a video game", "a video playing in a browser",
             "a social media feed", "an empty desktop with no windows"]


def text_embeddings(prompts):
    """One L2-normalised CLIP text embedding per prompt, from the same model as the video embeddings."""
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="laion2b_s34b_b79k")
    tokens = open_clip.get_tokenizer("ViT-B-32")(prompts)
    with torch.no_grad():
        return torch.nn.functional.normalize(model.encode_text(tokens), dim=-1).numpy()


np.save("prompts.npy", text_embeddings(FOCUSED + UNFOCUSED))  # 10 rows of 512, about 20 KB: commit it
Now every second has 10 similarities, one per caption. Use them with no training, as a rough guess, or as features:

from better import *
from features import change

texts = np.load("prompts.npy")


def zero_shot(x):
    """The chance that the closest captions are the unfocused ones. No training."""
    logits = 100 * x @ texts.T  # CLIP's own scale
    p = np.exp(logits - logits.max(axis=1, keepdims=True))
    return (p / p.sum(axis=1, keepdims=True))[:, 5:].sum(axis=1)


print(round(score([zero_shot(x) for x in xs], threshold=0.6), 3))
print(round(score(out_of_fold([x @ texts.T for x in xs], boost), threshold=0.4), 3))
print(round(score(out_of_fold([np.hstack([change(x), x @ texts.T]) for x in xs], boost), threshold=0.6), 3))
0.213
0.345
0.583
No training at all scores 0.21. That beats flagging everything, with ten captions and no train data.
10 caption columns score as well as 512 raw ones (0.345 against 0.337), so captions are a good way to say what's on screen.
Next to change they add almost nothing (0.583 against 0.578). Write better captions, and try more of them: people don't only slack on phones.
4. Look at the frames yourself
The embeddings are CLIP's view. A different model sees different things. The box gives you the frames of every test video (test/frames/<id>/000000.jpg...) and these models with no download: MobileNet V3 Small, ResNet-50, EfficientNet-B0 and DINOv2-small (what's installed):

from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

weights = MobileNet_V3_Small_Weights.DEFAULT
model = mobilenet_v3_small(weights=weights).eval()
model.classifier = torch.nn.Identity()  # drop the 1000-way head: keep the 576 numbers describing the frame
preprocess = weights.transforms()


def embed_frames(folder, batch=64):
    """One row of 576 numbers per frame, in frame order."""
    paths = sorted(Path(folder).glob("*.jpg"))
    rows = []
    with torch.no_grad():
        for i in range(0, len(paths), batch):
            images = torch.stack([preprocess(Image.open(p).convert("RGB")) for p in paths[i:i + batch]])
            rows.append(model(images).numpy())
    return np.concatenate(rows) if rows else np.zeros((0, 576), dtype=np.float32)
The catch: train videos don't come with frames. To train on these numbers, make frames for the train videos you want (Start Caught Slacking, step 5), run embed_frames on them once, and np.save the results. Then predict.py runs the same function on test/frames. Gains here are unproven: our best score so far uses only the given embeddings. Try it when you've run out of cheaper ideas.

5. The 60-minute budget
The hidden run is 60 minutes on 8 CPUs, with no GPU, for about 1,555 videos and 90,000 frames. Divide: 3,600 seconds over 90,000 frames is 40 milliseconds a frame for everything, with all 8 CPUs. Plan around that:

The given embeddings cost nothing. change and LightGBM on them take seconds. That's the whole of this guide's best score.
A model on every frame costs what it costs. MobileNet V3 Small took 21 ms a frame on 2 laptop threads. CLIP-sized models are about 20 minutes for the hidden set, DINOv2-small about 35. Time yours on 20 videos before you build on it.
Training runs inside your predict.py, every time. The demo run gets only 10 minutes. If training takes more than a few minutes, train on your laptop, save the model, and load it in predict.py:
import joblib

joblib.dump(model, "model.joblib")  # on your laptop, then commit it (GitHub's limit is 100 MB)
model = joblib.load("model.joblib")  # in predict.py
Use the same LightGBM and scikit-learn versions as the box: the Ship tab lists them, and you pin yours in requirements.txt if they differ.

Things that didn't work
Each of these looked clever and lost. We saved you the time:

Subtracting each video's average embedding, so the model sees "what's different from this person's usual screen": 0.18. A game is a game whoever is playing it.
Stacking the neighbours' 512 numbers: 0.33 (see above).
Merging stretches that are close, max_gap=2: it joined real stretches into false ones, and scored lower.
Your new predict.py
Save features.py and stretches.py as above, and this is the whole program. The first ship's data.py is unchanged.

import csv

import numpy as np
from lightgbm import LGBMClassifier

from data import load_train, shrink
from features import change
from stretches import stretches

test = np.load("test/embeddings.npz")
videos = list(csv.DictReader(open("test/videos.csv")))

# The demo run's videos are also in train. Leave them out, so the demo score is honest.
_, xs, ys = load_train(skip={row["id"] for row in videos})
x, y = shrink(np.concatenate([change(x) for x in xs]), np.concatenate(ys))
model = LGBMClassifier(n_estimators=200, learning_rate=0.05, verbose=-1).fit(x, y)

with open("predictions.csv", "w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["id", "start", "end"])
    for row in videos:
        seconds = test[row["id"]].astype(np.float32)
        if len(seconds):  # a video without frames gets no rows
            chance = model.predict_proba(change(seconds))[:, 1]
            for start, end in stretches(chance, threshold=0.6, width=5, min_seconds=3):
                out.writerow([row["id"], start, min(end, float(row["duration"]))])
Run it the same way as the first ship: make_test.py, then python predict.py. Training takes about 10 seconds. Commit, push and ship again.

What the box gives your code is in Ship Caught Slacking. To go past the given embeddings, Find the unfocused seconds covers your own model on the frames, and how to learn from your mistakes.