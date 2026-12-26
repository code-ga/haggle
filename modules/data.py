from collections.abc import Iterable, Sequence
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

Float1D = NDArray[np.float64]
Int1D = NDArray[np.int_]
Segment = tuple[float, float]
Interval = tuple[int, int]


class VideoRecord(TypedDict):
    id: str
    duration: float
    person: str
    segments: list[Segment]


def labels(video: VideoRecord, seconds: int) -> Int1D:
    """Build per-second 0/1 unfocused labels matching [int(start), ceil(end))."""
    y: Int1D = np.zeros(seconds, dtype=int)
    for start, end in video["segments"]:
        lo = max(0, int(start))
        hi = min(seconds, int(np.ceil(end)))
        if hi > lo:
            y[lo:hi] = 1
    return y


def load_train(
    skip: Iterable[str] = (),
    avoid_person_in_skip: bool = False,
    train_dir: Path = Path("train"),
) -> tuple[list[VideoRecord], list[NDArray[np.float32]], list[Int1D]]:
    """Load videos with non-empty embeddings, float32 features, and 0/1 labels."""
    skip_set = set(skip)
    json_path = train_dir / "train.json"
    npz_path = train_dir / "embeddings.npz"

    with json_path.open("r", encoding="utf-8") as f:
        raw_videos: list[VideoRecord] = json.load(f)

    skip_people: set[str] = (
        {video["person"] for video in raw_videos if video["id"] in skip_set}
        if avoid_person_in_skip
        else set()
    )

    videos: list[VideoRecord] = []
    xs: list[NDArray[np.float32]] = []
    ys: list[Int1D] = []

    with np.load(npz_path) as embeddings:
        for video in raw_videos:
            vid = video["id"]
            if vid in skip_set or vid not in embeddings:
                continue
            if avoid_person_in_skip and video["person"] in skip_people:
                continue
            emb = embeddings[vid]
            if emb.shape[0] == 0:
                continue
            videos.append(video)
            xs.append(emb.astype(np.float32))
            ys.append(labels(video, int(emb.shape[0])))

    return videos, xs, ys


# Deprecated: We migrate to ltsm architecture so we might dont try to balance dataset
def shrink(x, y):
    """Every unfocused second plus three times as many focused ones, picked at random."""
    rng = np.random.default_rng(0)
    unfocused = np.flatnonzero(y == 1)
    focused = rng.choice(np.flatnonzero(y == 0), 3 * len(unfocused), replace=False)
    keep = np.concatenate([unfocused, focused])
    return x[keep], y[keep]
