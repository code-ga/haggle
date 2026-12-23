Find the unfocused seconds
This guide is for going past the given embeddings: your own numbers from the frames, and learning from where your model is wrong. Do these first, because they have the model, the scoring and the settings:

Your first Week 2 ship
From seconds to stretches
Beat the baseline
1. Learn from your mistakes
A score tells you how good you are. The mistakes tell you what to build next. This works with any model. It uses the out_of_fold helper from Beat the baseline and its best features:

from better import *
from features import change
from stretches import stretches

SETTINGS = dict(threshold=0.6, width=5, min_seconds=3)
chances = out_of_fold([change(x) for x in xs], boost)

has_stretch = [i for i, v in enumerate(videos) if v["segments"]]
missed = [i for i in has_stretch if score(chances, [i], **SETTINGS) == 0]  # slacking we found none of
false_alarms = [i for i, v in enumerate(videos) if not v["segments"] and stretches(chances[i], **SETTINGS)]
print(len(has_stretch), "videos with a stretch;", len(missed), "missed completely;", len(false_alarms), "false alarms")

for i in missed[:5]:
    print(videos[i]["id"], "marked", videos[i]["segments"], "we said", stretches(chances[i], **SETTINGS))
1073 videos with a stretch; 803 missed completely; 192 false alarms
That's 3 in 4 videos with slacking, and the score is still 0.59. The reason: the score counts time. The missed stretches have a median of 1.5 seconds. The ones we caught have a median of 7 seconds, and they hold 2 in 3 of all the unfocused time. So:

Find what the model gets wrong in the long stretches first: they're worth the most.
Then open some missed videos, jump to the marked time and look. Is it slacking that looks like work, or work that looks like play? Each pattern is a feature to try.
Some mistakes are the reviewer's: each video was marked by one person. Don't chase every one.
2. Plain numbers from the frames
The box gives every test video as frames (what's in the box). Here are three cheap numbers per frame: how bright it is, how varied, and how much it changed since the frame before. It's the same idea as change, from the pixels. Install OpenCV with pip install opencv-python-headless.

from pathlib import Path

import cv2
import numpy as np


def frame_numbers(folder):
    """Three numbers per frame: how bright, how varied, and how much it changed since the frame before."""
    rows, before = [], None
    for path in sorted(Path(folder).glob("*.jpg")):
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE).astype(np.int16)
        changed = 0.0 if before is None else np.abs(gray - before).mean()
        rows.append([gray.mean(), gray.std(), changed])
        before = gray
    return np.array(rows)
frame_numbers("test/frames/<id>") gives one row per second. Train videos don't come with frames. Make them for the videos you want, with the FFmpeg command in Start Caught Slacking (step 5), run frame_numbers once on each, and np.save the results so you never redo it. Then stack them next to the change columns and train as in Beat the baseline. It's cheap in the box too: about 8 milliseconds a frame on my laptop.

Try other things a frame can tell you: how much of it is dark (a dark-theme editor against a bright game), how many sharp edges it has (text), the color histogram.

3. A bigger model on the frames
A pretrained vision model turns each frame into hundreds of numbers, like CLIP did. Beat the baseline, step 4, has the code, and the 60-minute math that decides what's affordable. Use it only after you've used up the cheaper ideas: a bigger model is slower, and it needs frames for your training videos.

What to read
The Guides page lists a short course or doc for each step: pandas, scikit-learn, CLIP, timm and more. They are the links at the bottom, picked for what this week uses.

When you're ready, Ship Caught Slacking has what the box gives predict.py and its time limits.