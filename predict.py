import csv
from pathlib import Path

import numpy as np

from modules.data import load_train
from modules.models import BaseModel
from modules.stretches import stretches
from pipelines.runner import Runner

WEIGHTS_PATH = Path("weights/model.joblib")
TEST_DIR = Path("test")
OUT_CSV = Path("predictions.csv")

# Bộ tham số đã chốt từ sweep OOF ở main.py / train.py --oof
POST_CFG = {
    "threshold": 0.5,
    "width": 5,
    "min_seconds": 3,
    "max_gap": 0,
}


def merge_and_clip(segments, duration: float):
    """Clip theo duration, sort và merge các đoạn giao/chạm nhau."""
    clipped = []
    for start, end in segments:
        s = max(0.0, float(start))
        e = min(float(duration), float(end))
        if e > s:
            clipped.append((s, e))
    if not clipped:
        return []
    clipped.sort()
    merged = [clipped[0]]
    for s, e in clipped[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def main():
    videos = list(csv.DictReader((TEST_DIR / "videos.csv").open(newline="")))
    with np.load(TEST_DIR / "embeddings.npz") as emb:
        test_xs = [
            emb[row["id"]] if row["id"] in emb else np.zeros((0, 512), dtype=np.float32)
            for row in videos
        ]

    runner = Runner(model=BaseModel())

    if WEIGHTS_PATH.exists():
        print(f"Loading model from {WEIGHTS_PATH}")
        model = Runner.load_model(WEIGHTS_PATH)
        print(f"Model PCA fitted: {model.check_pca_fitted()}")
    else:
        print(f"Fitting model on full train set (no weights found at {WEIGHTS_PATH})")
        _, train_xs, train_ys = load_train()
        model = runner.fit_full(train_xs, train_ys)

    print(f"Predicting chances for {len(test_xs)} test videos... and pca fitted: {model.check_pca_fitted()}")
    chances = runner.predict_chances(test_xs, model)

    with OUT_CSV.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "start", "end"])
        for row, c in zip(videos, chances):
            vid = row["id"]
            duration = float(row["duration"])
            if c is None or len(c) == 0 or duration <= 0:
                continue

            segs = merge_and_clip(stretches(c, **POST_CFG), duration)
            for start, end in segs:
                writer.writerow([vid, f"{start:.2f}", f"{end:.2f}"])


if __name__ == "__main__":
    main()
