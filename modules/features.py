import numpy as np


def change(x, lags=(1, 2, 3, 5, 10)):
    """How much the screen changes: each second against the one `lag` seconds before and after it (1 at the edges)."""
    columns = []
    for lag in lags:
        before_after = np.ones((len(x), 2), dtype=np.float32)
        if lag < len(x):
            same = (x[:-lag] * x[lag:]).sum(axis=1)  # second k against second k + lag
            before_after[lag:, 0] = same
            before_after[:-lag, 1] = same
        columns.append(before_after)
    return np.hstack(columns)