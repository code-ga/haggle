import csv
from pathlib import Path
from typing import TypedDict

from lightgbm import LGBMClassifier
import numpy as np
from numpy.typing import NDArray
from sklearn.decomposition import PCA

from modules.data import load_train, shrink
from modules.features import change
from modules.stretches import stretches

PCA_COMPONENTS = 16
PCA_STRIDE = 100
PCA_SEED = 42

LGBM_ESTIMATORS = 520
LGBM_LEARNING_RATE = 0.05

STRETCH_THRESHOLD = 0.6
STRETCH_WIDTH = 5
MIN_STRETCH_SECONDS = 3


class VideoRow(TypedDict):
    id: str
    duration: str
    frames: str


def _read_videos_csv(path: Path) -> list[VideoRow]:
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))  # type: ignore[arg-type]


def _build_features(
    embeddings: NDArray[np.float32],
    pca: PCA,
) -> NDArray[np.float32]:
    feats = np.hstack([change(embeddings), pca.transform(embeddings)])
    return np.asarray(feats, dtype=np.float32)


def main(
    test_dir: Path = Path("test"),
    output_path: Path = Path("predictions.csv"),
) -> None:
    videos = _read_videos_csv(test_dir / "videos.csv")
    skip_ids = {row["id"] for row in videos}

    # Demo run videos may overlap train; exclude them so local/demo scoring is honest.
    _, xs, ys = load_train(skip=skip_ids)

    all_frames = np.concatenate(xs)
    pca = PCA(
        n_components=PCA_COMPONENTS,
        whiten=True,
        random_state=PCA_SEED,
    ).fit(all_frames[::PCA_STRIDE])

    feature_blocks = [_build_features(x, pca) for x in xs]
    x_train, y_train = shrink(np.concatenate(feature_blocks), np.concatenate(ys))

    model = LGBMClassifier(
        n_estimators=LGBM_ESTIMATORS,
        learning_rate=LGBM_LEARNING_RATE,
        verbose=-1,
    ).fit(x_train, y_train)

    with np.load(test_dir / "embeddings.npz") as test_embeddings:
        with output_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["id", "start", "end"])

            for row in videos:
                vid = row["id"]
                duration = float(row["duration"])
                seconds = np.asarray(test_embeddings[vid], dtype=np.float32)

                if seconds.shape[0] == 0:  # videos with no frames emit no rows
                    continue

                features = _build_features(seconds, pca)
                chance = model.predict_proba(features)[:, 1]

                for start, end in stretches(
                    chance,
                    threshold=STRETCH_THRESHOLD,
                    width=STRETCH_WIDTH,
                    min_seconds=MIN_STRETCH_SECONDS,
                ):
                    clipped_end = min(float(end), duration)
                    if start < clipped_end:
                        writer.writerow([vid, start, clipped_end])


if __name__ == "__main__":
    main()