What's an embedding?
An embedding is a list of numbers that describes a picture. For every second of every video, we saved one, so you can train a model without opening a single video. This guide shows what they are, how to load them, and how to label them. Your first Week 2 ship is next.

What's in a row
For each second we took one frame, the picture on screen. We showed it to CLIP, an AI model that learned from millions of pictures with captions. CLIP answered with 512 numbers.

Pictures that look alike get numbers that are close.
A code editor and another code editor: close. A code editor and a game: far.
You never need to know what number 37 means. You compare rows with each other.
Get the files
train.json, from the Data tab. You need to be signed in.
embeddings.npz, about 385 MB, no sign-in: download it. Or in a terminal (on Windows PowerShell, type curl.exe):
curl -L -o train/embeddings.npz https://github.com/ThisisShashwat/haggle-data/releases/download/caught-slacking/embeddings.npz
Make a project folder with a train folder inside, and put both files in it. The box lays your code's train folder out the same way, so the code you write here runs there unchanged.
Add a .gitignore with one line, train/, so they never reach GitHub.
Install the libraries: uv add numpy scikit-learn, or pip install numpy scikit-learn.
Open them
import json
import numpy as np

videos = json.load(open("train/train.json"))
embeddings = np.load("train/embeddings.npz")

video = next(v for v in videos if v["segments"])  # the first one with an unfocused stretch
x = embeddings[video["id"]]
print(video["segments"], x.shape, x.dtype)
[[19.466, 20.553]] (28, 512) float16
embeddings.npz has one array per video id. Each is (seconds, 512): row k is second k. They are float16 to keep the file small, so turn them into float32 before maths: x = x.astype(np.float32).

A video FFmpeg couldn't read has (0, 512). Skip it.

Compare two seconds
Every row is scaled to length 1 (the box's are the same). That makes a dot product the cosine similarity: 1 means the same picture, lower means more different.

x = x.astype(np.float32)
print(x[0] @ x[1])  # second 0 against second 1

same = (x[:-1] * x[1:]).sum(axis=1)  # every second against the next one
print(same.round(2))
print(same.argmin())
Most numbers sit between 0.5 and 1: near 1 when the screen hardly moves, lower when it changes. The lowest here is at 20: seconds 20 and 21 look the least alike, right where the stretch ends. Not every drop is slacking, though: people switch windows to work too. That's why a model needs many examples.

Label every second
segments gives stretches in seconds, like [19.466, 20.553]. A model wants one answer per second. Second k covers k to k + 1. Label it 1 if a stretch touches it, else 0:

def labels(video, seconds):
    y = np.zeros(seconds, dtype=int)
    for start, end in video["segments"]:
        y[int(start):int(np.ceil(end))] = 1
    return y

y = labels(video, len(x))
print(np.flatnonzero(y))
[19 20]
Use the number of rows in the array for seconds, not duration: they can differ by a second.

One table for everything
Put this in a file called data.py. The next guides use it, and so can your predict.py.

import json

import numpy as np


def labels(video, seconds):
    """0 or 1 for every second: 1 when an unfocused stretch touches it."""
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
Try it:

from data import load_train

videos, xs, ys = load_train()
x_all, y_all = np.concatenate(xs), np.concatenate(ys)
print(x_all.shape, y_all.mean().round(4))
(375033, 512) 0.0478
That's a table: 375,033 rows (seconds) and 512 columns, plus a 0 or 1 for each row. About 1 second in 20 is unfocused, so a model that always says "focused" is right 95% of the time and scores 0.

Next: Your first Week 2 ship trains a model on this table and ships it.