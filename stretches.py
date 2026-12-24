from scipy.ndimage import uniform_filter1d


def stretches(chance, threshold=0.4, width=1, min_seconds=3, max_gap=0):
    """Per-second chances in, (start, end) pairs out."""
    chance = uniform_filter1d(chance, width, mode="nearest")  # a width of 1 changes nothing
    found, start = [], None
    for k, c in enumerate(list(chance) + [0]):  # the extra 0 closes a run at the very end
        if c > threshold and start is None:
            start = k
        elif c <= threshold and start is not None:
            found.append([start, k])
            start = None
    merged = []
    for start, end in found:
        if merged and start - merged[-1][1] <= max_gap:  # close to the one before: join them
            merged[-1][1] = end
        else:
            merged.append([start, end])
    return [(start, end) for start, end in merged if end - start >= min_seconds]