from typing import Iterable, Sequence, TypeAlias

# Type Aliases for interval spans and datasets
Span: TypeAlias = Sequence[float]  # Represents a [start, end] pair (tuple or list)
VideoSpans: TypeAlias = Sequence[Span]  # Spans for a single video
DatasetSpans: TypeAlias = Sequence[VideoSpans]  # Spans for all videos in a dataset


def overlap(a: VideoSpans, b: VideoSpans) -> float:
    """Calculate the total overlapping duration between two lists of spans."""
    return float(
        sum(max(0.0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)
    )


def merge(spans: Iterable[Span], duration: float) -> list[list[float]]:
    """Clip spans to the timelapse duration [0, duration] and join overlapping stretches."""
    out: list[list[float]] = []

    # Sort and clip spans to bounds
    clipped_spans = sorted(
        (max(0.0, float(s)), min(float(e), float(duration))) for s, e in spans
    )

    for s, e in clipped_spans:
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], float(e))
        elif s < e:
            out.append([float(s), float(e)])

    return out


def f1(
    actual: DatasetSpans,
    predicted: DatasetSpans,
    durations: Sequence[float],
) -> float:
    """Calculate micro F1 score across all timelapses."""
    merged_predicted: list[list[list[float]]] = [
        merge(p, d) for p, d in zip(predicted, durations)
    ]
    found: float = sum(overlap(a, p) for a, p in zip(actual, merged_predicted))
    total: float = sum(
        e - s for v in list(actual) + list(merged_predicted) for s, e in v
    )
    return (2.0 * found / total) if total > 0 else 1.0
