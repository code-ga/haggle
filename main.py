from modules.data import load_train
from modules.models import make_cnn1d
from pipelines.runner import Runner


def main():
    videos, xs, ys = load_train()
    people = [v["person"] for v in videos]
    runner = Runner()
    chances = runner.out_of_fold_seq(xs, ys, people, make_cnn1d)
    grid = [
        {"threshold": t, "width": w, "min_seconds": m}
        for t in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
        for w in (1, 3, 5, 7, 9, 10)
        for m in (1, 3, 5, 7, 9, 10)
    ]
    for score_val, cfg in runner.sweep(chances, videos, grid):
        print(f"{score_val:.3f}", cfg)


if __name__ == "__main__":
    main()
