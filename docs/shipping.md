Ship Caught Slacking
This is what your predict.py gets when you ship. For a short one that works, start from Your first Week 2 ship. A ship needs the same four things as Week 1, in Your first ship.

What runs your code
A box with 8 CPUs, 16 GB of memory, no GPU and no internet. Installing your requirements.txt, with internet, gets 5 minutes. Then we run python predict.py twice, as in Week 1: first on 20 public train videos (10 minutes, and those guesses go on your ship's page), then on the hidden videos (60 minutes, and that's your score).

What's next to predict.py
Two read-only folders:

train/ has train.json and embeddings.npz: the same two files as the Data tab.
test/ has videos.csv with the columns id,duration,frames, an embeddings.npz, and frames/<id>/000000.jpg, 000001.jpg, and so on for every video.
Loop over videos.csv. In the first run test/ holds the 20 public videos and in the second the hidden ones, laid out the same.

Frames: one a second, 448 pixels wide, JPEG. Frame k is the picture nearest to second k.
Embeddings: one array per video id, shape (frames, 512), float16, L2-normalised, from open_clip's ViT-B-32 (laion2b_s34b_b79k) on the saved frame. A video FFmpeg can't read has 0 frames and a (0, 512) array, so predict nothing for it.
What's installed
Week 1's packages, plus CPU PyTorch, torchvision, open_clip, timm, Pillow and headless OpenCV. These weights are already in the box, and the usual calls find them with no download:

open_clip ViT-B-32, laion2b_s34b_b79k
torchvision mobilenet_v3_small, resnet50 and efficientnet_b0, default weights
timm vit_small_patch14_dinov2.lvd142m
Anything else on PyPI goes in requirements.txt.

Your own weights
GitHub refuses files over 100 MB. Put big weights in a GitHub release or on Hugging Face, and list the links in a weights.txt in your repo: one URL per line, at most 5, nothing but GitHub release files and Hugging Face files. They download while we install, into weights/ next to predict.py. Smaller weights can just be committed.

https://github.com/YOUR-NAME/YOUR-REPO/releases/download/v1/model.joblib
Then predict.py loads weights/model.joblib. Save a model with the same library versions as the box (how, the 60-minute budget).

What you hand back
A predictions.csv with the header id,start,end: one row per unfocused stretch, in seconds. A video with none has no rows. Keep it under 512 KB.

Before scoring, each video's stretches are clipped to the video and merged where they overlap, so repeating a stretch gains nothing. A file is refused if the header is different, an id isn't in test/, a start or end isn't a finite number, or a start isn't below its end. The score is time F1 pooled over the hidden videos, like the Overview: 30% of them show on the live board and the other 70% decide the final.

Try it before you ship
Embeddings only: Your first Week 2 ship has a short script that lays out a test/ folder from 100 train videos. Run python predict.py, then score predictions.csv as in From seconds to stretches.
With frames: make frames for a few train videos with the FFmpeg command in Start Caught Slacking, one folder per id under test/frames/, and add their rows to test/videos.csv.
Those videos are also in train/. Skip them when you train, as load_train(skip=...) does, or the score looks better than it is.

Time it. Your whole run has to fit in 60 minutes for about 1,555 videos, and the demo run in 10. Time a few videos and scale up: Beat the baseline has the math.

Ship it
Put the repo on GitHub, fill in the Ship tab and press the button. We check your repo first and list anything to fix. You can ship up to 10 times a day, and the form starts from your last ship. The 30-minute commit rule and the hours work like Week 1.