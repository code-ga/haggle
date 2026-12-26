import argparse
import csv
import json
from pathlib import Path


def load_durations(videos_csv: Path | None) -> dict[str, float]:
    """Đọc duration theo id từ test/videos.csv nếu có."""
    if videos_csv is None or not videos_csv.exists():
        return {}
    durations: dict[str, float] = {}
    with videos_csv.open("r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            vid = row["id"]
            if "duration" in row and row["duration"] != "":
                durations[vid] = float(row["duration"])
    return durations


def load_ground_truth(
    gt_path: Path,
) -> tuple[dict[str, list[list[float]]], dict[str, float]]:
    """Đọc segments_gt.json (cấu trúc giống train.json) -> (segments_by_id, durations_by_id)."""
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        records = data.get("videos") or data.get("items") or []
    else:
        records = data

    segments_by_id: dict[str, list[list[float]]] = {}
    durations_by_id: dict[str, float] = {}
    for item in records:
        vid = str(item["id"])
        segs = [[float(s), float(e)] for s, e in item.get("segments", [])]
        segments_by_id[vid] = segs
        if "duration" in item and item["duration"] is not None:
            durations_by_id[vid] = float(item["duration"])
    return segments_by_id, durations_by_id


def load_predictions(pred_csv: Path) -> dict[str, list[list[float]]]:
    """Đọc predictions.csv (header: id,start,end) và kiểm tra tính hợp lệ cơ bản."""
    preds_by_id: dict[str, list[list[float]]] = {}
    with pred_csv.open("r", newline="", encoding="utf-8") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != ["id", "start", "end"]:
            raise ValueError(
                f"Header không hợp lệ: {header!r} (mong đợi ['id', 'start', 'end'])"
            )

        for line_no, row in enumerate(reader, start=2):
            if not row:
                continue
            if len(row) != 3:
                raise ValueError(f"Dòng {line_no} sai số cột: {row!r}")
            vid, s_raw, e_raw = row
            start = float(s_raw)
            end = float(e_raw)
            if not (start < end):
                raise ValueError(f"Dòng {line_no} có start >= end: {row!r}")
            preds_by_id.setdefault(vid, []).append([start, end])
    return preds_by_id


def merge_spans(spans: list[list[float]], duration: float | None) -> list[list[float]]:
    """Clip theo [0, duration] (nếu có) và gộp các đoạn giao/chạm nhau."""
    clipped: list[list[float]] = []
    for s, e in spans:
        lo = max(0.0, float(s))
        hi = float(e) if duration is None else min(float(e), float(duration))
        if lo < hi:
            clipped.append([lo, hi])

    clipped.sort(key=lambda x: (x[0], x[1]))
    merged: list[list[float]] = []
    for s, e in clipped:
        if merged and s <= merged[-1][1]:
            if e > merged[-1][1]:
                merged[-1][1] = e
        else:
            merged.append([s, e])
    return merged


def overlap_total(a: list[list[float]], b: list[list[float]]) -> float:
    """Tổng thời gian giao nhau giữa hai danh sách đoạn đã merge."""
    total = 0.0
    i = j = 0
    while i < len(a) and j < len(b):
        s1, e1 = a[i]
        s2, e2 = b[j]
        ov = min(e1, e2) - max(s1, s2)
        if ov > 0.0:
            total += ov
        if e1 < e2:
            i += 1
        else:
            j += 1
    return total


def score_predictions(
    pred_csv: Path,
    gt_path: Path,
    videos_csv: Path | None = None,
    strict_ids: bool = False,
) -> dict[str, float | int]:
    gt_segs, gt_durations = load_ground_truth(gt_path)
    csv_durations = load_durations(videos_csv)
    durations = {**gt_durations, **csv_durations}

    preds_by_id = load_predictions(pred_csv)

    unknown_ids = sorted(set(preds_by_id) - set(gt_segs))
    if unknown_ids:
        msg = f"Có {len(unknown_ids)} id trong predictions.csv không có trong ground truth (vd: {unknown_ids[:5]})"
        if strict_ids:
            raise ValueError(msg)
        print(f"Cảnh báo: {msg}")

    all_ids = sorted(set(gt_segs) | (set(preds_by_id) if strict_ids else set()))

    total_overlap = 0.0
    total_gt_time = 0.0
    total_pred_time = 0.0

    for vid in all_ids:
        dur = durations.get(vid)
        actual = merge_spans(gt_segs.get(vid, []), dur)
        predicted = merge_spans(preds_by_id.get(vid, []), dur)

        total_overlap += overlap_total(actual, predicted)
        total_gt_time += sum(e - s for s, e in actual)
        total_pred_time += sum(e - s for s, e in predicted)

    denom = total_gt_time + total_pred_time
    f1 = (2.0 * total_overlap / denom) if denom > 0.0 else 1.0
    precision = (
        (total_overlap / total_pred_time)
        if total_pred_time > 0.0
        else (1.0 if total_gt_time == 0.0 else 0.0)
    )
    recall = (total_overlap / total_gt_time) if total_gt_time > 0.0 else 1.0

    return {
        "videos": len(all_ids),
        "f1": f1,
        "precision": precision,
        "recall": recall,
        "overlap_sec": total_overlap,
        "gt_sec": total_gt_time,
        "pred_sec": total_pred_time,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Chấm điểm predictions.csv theo test/segments_gt.json"
    )
    parser.add_argument("--pred", type=Path, default=Path("predictions.csv"))
    parser.add_argument("--gt", type=Path, default=Path("test/segments_gt.json"))
    parser.add_argument("--videos-csv", type=Path, default=Path("test/videos.csv"))
    parser.add_argument("--strict-ids", action="store_true")
    args = parser.parse_args()

    metrics = score_predictions(
        pred_csv=args.pred,
        gt_path=args.gt,
        videos_csv=args.videos_csv,
        strict_ids=args.strict_ids,
    )
    print(
        f"F1: {metrics['f1']:.4f} | P: {metrics['precision']:.4f} | R: {metrics['recall']:.4f} "
        f"| videos: {metrics['videos']} | overlap: {metrics['overlap_sec']:.1f}s "
        f"| gt: {metrics['gt_sec']:.1f}s | pred: {metrics['pred_sec']:.1f}s"
    )


if __name__ == "__main__":
    main()
