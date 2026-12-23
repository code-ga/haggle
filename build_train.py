import pandas as pd

videos = pd.read_json("train/train.json")
print((videos.segments.str.len() > 0).mean())  # the share of videos with any unfocused stretch
stretches = videos.segments.explode().dropna()
print(sum(end - start for start, end in stretches) / videos.duration.sum())  # the share of all time that's unfocused
print(videos.duration.describe())  # how long the videos are, in seconds
print(videos.person.value_counts().describe())  # how many videos each person has