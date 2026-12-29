import torch

from modules.data import load_train
from modules.models import CNN1DAdapter
from pipelines.runner import Runner


def main():
    videos, xs, ys = load_train()
    people = [v["person"] for v in videos]
    runner = Runner()
    make_cnn = lambda: CNN1DAdapter(pca_components=16, clip_prompts=None, epochs=20,device="cuda" if torch.cuda.is_available() else "cpu")
    chances = runner.out_of_fold_seq(xs, ys, people, make_cnn)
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
