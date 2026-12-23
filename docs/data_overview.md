Start Caught Slacking
Caught Slacking gives you timelapses of people coding and asks one question: when did they stop working? This guide gets you the data and a feel for it. Then What's an embedding? turns it into a table, and Your first Week 2 ship ships a model. Set up VS Code and Hackatime first (setup guide): hours it didn't track don't count.

1. Get the data
From the Data tab:

train.json, about 1 MB. You need to be signed in. It's the labels and a link to each video, not the videos.
The train embeddings, embeddings.npz, about 385 MB, no sign-in needed. Every train video is already turned into numbers, one set per second (step 3). You can start with no video download at all.
Make a project folder with a train folder inside, and put both files in it. The box lays your code's train folder out the same way.
Add a .gitignore with train/ and videos/, so none of it reaches GitHub (how).
2. Look before you build
Load it with pandas (Kaggle: Pandas if you haven't used it) and answer four questions before you write a model:

import pandas as pd

videos = pd.read_json("train/train.json")
print((videos.segments.str.len() > 0).mean())  # the share of videos with any unfocused stretch
stretches = videos.segments.explode().dropna()
print(sum(end - start for start, end in stretches) / videos.duration.sum())  # the share of all time that's unfocused
print(videos.duration.describe())  # how long the videos are, in seconds
print(videos.person.value_counts().describe())  # how many videos each person has
How many timelapses have any unfocused time? About 1 in 6.
How much of all the video is unfocused? About 4 seconds in 100.
How long are the videos? Half are under 45 seconds, most under 2 minutes, a few run past 20 minutes.
How many timelapses does each person have? Half have 5 or fewer, some have over 100. There are 424 people.
The second answer is the whole challenge. A model that says "focused" for every second is right 96 times in 100 and scores 0.

3. Pick your route
Your predict.py will get every hidden timelapse as one picture per second, plus a CLIP embedding of each picture: 512 numbers that describe what's on screen (what's in the box). So build for 1 frame per second.

Embeddings: a laptop and an evening. One array per video, row k is second k. The hidden videos are made the same way, so a model trained on these works on them. What's an embedding? shows how to use them.
Frames: bring your own vision model. You make frames from the videos (step 5), train on your own machine, and ship the weights. Find the unfocused seconds starts you off.
Not sure? Start with embeddings: our best example score uses only those. Add frames later.

4. Watch a few
Download about 10 timelapses, half with segments. Do it one at a time with requests, streaming each one to a file (how). Name each file after its id and skip files you already have, so you can stop and pick up later.
Open five that have segments in any video player and jump to each start. Then watch a few with none. Write down what changes on screen when someone drifts off: another app, a game or video filling the screen, nothing moving at all. Every item on that list is a feature to try later.
All 6,060 videos come to about 67 GB, served by Hack Club's own servers. They aren't a download site, so only get what you need.

Keep three things in mind:

These are timelapses. Times are seconds of video, not real time, and many segments last only a few seconds.
Hack Club projects aren't only code. CAD, circuit design, a design tool or docs in a browser can all be focused work.
Each video was marked by one reviewer, so some labels are wrong. Don't chase every one.
These are real people's screens. Don't share clips or frames from them, keep them out of your ship's screenshot, and don't try to find out who they are.

5. Make frames (frames route only)
The box gives your code frames made with one exact command. Use it, so your frames match.

Download about 200 timelapses the same way as step 4: half with segments, from as many different people as you can. That's a few gigabytes.
Install FFmpeg (download), make a folder per video, and run this on each video. The fps filter does the 1 a second (docs):
ffmpeg -nostdin -loglevel error -i VIDEO -vf fps=1,scale=448:-2 -start_number 0 -q:v 3 OUT/%06d.jpg
000000.jpg is second 0, 000001.jpg is second 1, and so on, each 448 pixels wide. A video FFmpeg can't read makes no frames, in the box too: skip it.
Save whatever your model computes from the frames with numpy.save, so you decode and embed each video once, not every time you rerun your notebook.
To match the embeddings in embeddings.npz, embed a saved JPEG with open_clip's ViT-B-32 (laion2b_s34b_b79k), the model's own preprocessing, and L2-normalise the result.

6. Next
What's an embedding? loads the embeddings, labels every second, and builds the table a model learns from.