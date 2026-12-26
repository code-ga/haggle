import argparse
from pathlib import Path

import numpy as np

from modules.data import load_train
from modules.models import BaseModel
from pipelines.runner import Runner


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="weights/model.joblib")
    p.add_argument("--oof-out", default="weights/oof_chances.npz")
    p.add_argument(
        "--skip-file", default=None, help="Optional txt/csv of video ids to exclude"
    )
    p.add_argument(
        "--oof", action="store_true", help="Compute GroupKFold OOF chances & sweep"
    )
    return p.parse_args()


def load_skip_ids(skip_file: str | None) -> set[str]:
    if not skip_file:
        return set()
    path = Path(skip_file)
    if not path.exists():
        return set()
    return {
        line.strip().split(",")[0]
        for line in path.read_text().splitlines()
        if line.strip()
    }


def main():
    args = parse_args()
    skip_ids = load_skip_ids(args.skip_file)

    videos, xs, ys = load_train(skip=skip_ids)
    runner = Runner(model=BaseModel())

    runner.fit_full(xs, ys, save_path=args.out)
    print(f"Saved model to {args.out} (videos={len(videos)}, skipped={len(skip_ids)})")

    if args.oof:
        people = np.array([v["person"] for v in videos])
        chances = runner.out_of_fold_chances(xs, ys, people, n_splits=5)
        video_ids = [v["id"] for v in videos]
        np.savez(
            args.oof_out,
            ids=np.array(video_ids),
            **{vid: c for vid, c in zip(video_ids, chances)},
        )
        print(f"Saved OOF chances to {args.oof_out}")

        grid = [
            {"threshold": t, "width": 5, "min_seconds": 3}
            for t in [i / 10 for i in range(1, 10)]
        ]
        for score_val, cfg in runner.sweep(chances, videos, grid):
            print(f"OOF F1={score_val:.4f} | {cfg}")


if __name__ == "__main__":
    main()
