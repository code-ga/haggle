From seconds to stretches
Your model gives every second a chance of being unfocused. The score wants stretches: [start, end] pairs. This guide covers the step in between, and how to score yourself fairly on your laptop before you ship. You need data.py from Your first Week 2 ship.

Seconds to stretches
Smooth. One second's chance jumps around. Average it with its neighbours.
Threshold. A second above the threshold is unfocused.
Join. A run of unfocused seconds is one stretch.
Merge. Two stretches with a tiny gap between them can become one.
Drop. Throw away stretches shorter than min_seconds.
Save this as stretches.py. Your predict.py can use it too:

from scipy.ndimage import uniform_filter1d


def stretches(chance, threshold=0.4, width=1, min_seconds=3, max_gap=0):
    """Per-second chances in, (start, end) pairs out."""
    chance = uniform_filter1d(chance, width, mode="nearest")  # a width of 1 changes nothing
    found, start = [], None
    for k, c in enumerate(list(chance) + [0]):  # the extra 0 closes a run at the very end
        if c > threshold and start is None:
            start = k
        elif c <= threshold and start is not None:
            found.append([start, k])
            start = None
    merged = []
    for start, end in found:
        if merged and start - merged[-1][1] <= max_gap:  # close to the one before: join them
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged if end - start >= min_seconds]
A stretch from second 8 to second 11 is seconds 8, 9 and 10. In predict.py, replace your stretches function with from stretches import stretches and call stretches(chance, threshold=0.4, min_seconds=3).

Score yourself
You can't see the hidden score, so build one. Three rules:

Use the real score. Copy the code block from the Overview into scoring.py. It has f1, and it's exactly how you're ranked.
Hold out whole people. The hidden videos come from 120 people who aren't in train.json. If one person's videos are on both sides of your split, your model learns their screen, not slacking, and your score lies. GroupKFold with groups set to person keeps each person on one side (how). Never split random seconds.
Score stretches, not seconds. Turn each video's chances into stretches first, then call f1.
Save this as cv.py:

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from data import load_train, shrink
from scoring import f1
from stretches import stretches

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
Try it in a notebook or a new file. It takes under a minute:

from cv import *

chances = out_of_fold_chances()
print("default", round(score(chances), 3))
print("everything", round(score([np.ones(len(x)) for x in xs], threshold=0.5, min_seconds=1), 3))
default 0.337
everything 0.082
Every number you try is compared with the first: flagging every second scores 0.08, and flagging nothing scores 0. The logistic regression from the first ship scores about 0.34.

Tune one setting at a time
for min_seconds in (1, 2, 3, 5, 8):
    print("min_seconds", min_seconds, round(score(chances, min_seconds=min_seconds), 3))
for threshold in (0.3, 0.4, 0.5, 0.6):
    print("threshold", threshold, round(score(chances, threshold=threshold), 3))
min_seconds 1 0.252
min_seconds 2 0.311
min_seconds 3 0.337
min_seconds 5 0.359
min_seconds 8 0.363
threshold 0.3 0.287
threshold 0.4 0.337
threshold 0.5 0.347
threshold 0.6 0.309
What this says about this model:

A minimum length helps a lot. One-second blips are almost always wrong. Going from 1 to 3 gains 0.08.
0.5 is not special. The best threshold depends on your model, and it's rarely exactly 0.5. A model that saw 3 focused seconds for each unfocused one is more eager to say "unfocused" than one that saw them all.
Smoothing and merging gain nothing here. Try width=5 and max_gap=2 yourself: both score lower for this weak model. A better model has cleaner chances, and they may start to help.
Don't tune to noise
You try many settings on the same videos, so the best one looks better than it is. Check it on people you didn't tune on:

half = set(sorted(set(people))[::2])  # every second person
tune = [i for i, p in enumerate(people) if p in half]
check = [i for i, p in enumerate(people) if p not in half]

grid = [(t, m) for t in (0.3, 0.4, 0.5, 0.6) for m in (3, 5, 8, 12)]
best = max(grid, key=lambda g: score(chances, tune, threshold=g[0], min_seconds=g[1]))
print("best", best, round(score(chances, tune, threshold=best[0], min_seconds=best[1]), 3))
print("same settings, other people", round(score(chances, check, threshold=best[0], min_seconds=best[1]), 3))
print("default settings, other people", round(score(chances, check), 3))
best (0.4, 12) 0.432
same settings, other people 0.266
default settings, other people 0.281
The settings that looked best (0.43) did worse on other people (0.27) than the plain defaults (0.28). People differ a lot and a few long stretches decide the score, so any one number is noisy. Trust a setting only if it helps on both halves. Don't expect your hidden score to match your local one: expect it to be close.

Next: Beat the baseline.