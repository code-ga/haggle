def overlap(a, b):
    return sum(max(0, min(e1, e2) - max(s1, s2)) for s1, e1 in a for s2, e2 in b)

def merge(spans, duration):  # clip to the timelapse, join stretches that overlap
    out = []
    for s, e in sorted((max(0, s), min(e, duration)) for s, e in spans):
        if out and s <= out[-1][1]:
            out[-1][1] = max(out[-1][1], e)
        elif s < e:
            out.append([s, e])
    return out

def f1(actual, predicted, durations):  # one list of [start, end] pairs per timelapse, same order
    predicted = [merge(p, d) for p, d in zip(predicted, durations)]
    found = sum(overlap(a, p) for a, p in zip(actual, predicted))
    total = sum(e - s for v in actual + predicted for s, e in v)
    return 2 * found / total if total else 1.0