import numpy as np

from modules.data import load_train
from modules.models import BaseModel
from pipelines.runner import Runner


def main():
    videos, xs, ys = load_train()
    people = np.array([v["person"] for v in videos])
    runner = Runner(model=BaseModel())
    runner.model.init_pca(xs)
    chances = runner.out_of_fold_chances(xs, ys, people, n_splits=10)
    grid = [
        {"threshold": t, "width": w, "min_seconds": m}
        for t in (0.3, 0.4, 0.5, 0.6, 0.7)
        for w in (1, 3, 5)
        for m in (1, 3, 5)
    ]
    for score_val, cfg in runner.sweep(chances, videos, grid):
        print(f"{score_val:.3f}", cfg)


if __name__ == "__main__":
    main()
