from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
from numpy.typing import NDArray
from sklearn.model_selection import GroupShuffleSplit


class VideoRecord(TypedDict):
    id: str
    person: str
    duration: float
    segments: list[tuple[float, float]]


def build_test_split(
    train_dir: Path = Path("train"),
    test_dir: Path = Path("test"),
    n_videos: int = 100,
    seed: int = 0,
    write_labels_sidecar: bool = True,
) -> None:
    """Create a person-disjoint mock test/ folder matching the submission layout."""
    train_json_path = train_dir / "train.json"
    train_npz_path = train_dir / "embeddings.npz"

    with train_json_path.open("r", encoding="utf-8") as f:
        all_videos: list[VideoRecord] = json.load(f)

    with np.load(train_npz_path) as train_emb:
        available = [v for v in all_videos if v["id"] in train_emb]
        if not available:
            raise RuntimeError("No matching video IDs found in train/embeddings.npz")

        groups = np.array([v["person"] for v in available])
        indices = np.arange(len(available))

        test_size = min(n_videos / len(available), 0.5)
        splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
        train_idx, test_idx = next(splitter.split(indices, groups=groups))

        selected_idx = test_idx[:n_videos]
        test_videos = [available[int(i)] for i in selected_idx]
        train_keep_videos = [available[int(i)] for i in train_idx]

        test_dir.mkdir(parents=True, exist_ok=True)

        emb_payload: dict[str, NDArray[np.float16]] = {}
        video_rows: list[tuple[str, float, int]] = []

        for v in test_videos:
            vid = v["id"]
            arr = train_emb[vid]
            emb_payload[vid] = arr
            video_rows.append((vid, float(v["duration"]), int(arr.shape[0])))

    # Save embeddings.npz in the same layout as submission test/
    np.savez(test_dir / "embeddings.npz", **emb_payload)

    # test/videos.csv: id,duration,frames
    with (test_dir / "videos.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "duration", "frames"])
        writer.writerows(video_rows)

    # Keep holdout IDs/people outside train/ (or in a dedicated split manifest)
    avoid_path = train_dir / "holdout_people.csv"
    with avoid_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "person"])
        for v in test_videos:
            writer.writerow([v["id"], v["person"]])

    # Optional local-only ground truth for scoring predictions.csv (do not ship)
    if write_labels_sidecar:
        gt_path = test_dir / "segments_gt.json"
        with gt_path.open("w", encoding="utf-8") as f:
            json.dump(
                [
                    {
                        "id": v["id"],
                        "person": v["person"],
                        "duration": v["duration"],
                        "segments": v["segments"],
                    }
                    for v in test_videos
                ],
                f,
                indent=2,
            )

    # Sanity check: zero person overlap between mock train and mock test
    test_people = {v["person"] for v in test_videos}
    train_people = {v["person"] for v in train_keep_videos}
    overlap = test_people & train_people
    if overlap:
        raise AssertionError(f"Person leakage detected in split: {sorted(overlap)[:5]}")


if __name__ == "__main__":
    build_test_split(n_videos=100, seed=0)
