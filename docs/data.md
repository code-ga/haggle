One row per timelapse, 6,060 of them from 424 people. Predict segments, the stretches a reviewer marked as unfocused.

train.json is a list of rows. pandas.read_json("train.json") reads it.
The videos aren't in the file: video_url links to each one. All of them together come to tens of gigabytes, so start with a few hundred.
Times are seconds into the video, not real time. A few segments run a little past the end; treat the end as the end.
Most timelapses have no unfocused time at all: segments is [].
Each video was marked by one reviewer, so expect some noise.
The hidden timelapses come from 120 people who aren't in this file. Split your validation by person too, or your score will look better than it really is.
No names. Please don't try to find the people behind the videos, and don't upload the file or the videos to your repo.
{"id": "a1b2c3d4", "person": "9f3e1a", "video_url": "https://.../video.mp4", "duration": 42.5, "segments": [[12.0, 15.5]]}
Column	Meaning
id	Random row id
person	Random id for whoever recorded it. Same person, same id
video_url	The timelapse, MP4 or WebM
duration	Length of the video in seconds
segments	Unfocused stretches as [start, end] pairs in seconds. The label

Files
train.json

6,060 timelapses and their unfocused seconds

embeddings.npz

A CLIP vector for each second of every train timelapse (375 MB)

