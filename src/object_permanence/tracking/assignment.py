"""Minimum-cost one-to-one assignment (Hungarian algorithm), NumPy only."""

from __future__ import annotations

import numpy as np


def assign(cost: np.ndarray) -> list[tuple[int, int]]:
    """Match rows to columns, at most one each.

    ``cost`` is (R, C); ``inf`` forbids a pair. Returns sorted (row, column)
    pairs that match as many rows as possible and, among those, have the lowest
    total cost. Needs no SciPy; O(n^3), intended for tens of objects.
    """
    cost = np.asarray(cost, dtype=np.float64)
    if cost.ndim != 2:
        raise ValueError("cost must be 2-D")
    if np.isnan(cost).any() or (cost < 0).any():
        raise ValueError("costs must be non-negative and not NaN")
    if cost.size == 0:
        return []
    allowed = np.isfinite(cost)
    if cost.shape[0] > cost.shape[1]:
        return sorted((r, c) for c, r in assign(cost.T))
    rows, cols = cost.shape
    # A forbidden pair costs more than any set of allowed ones.
    forbidden = (cost[allowed].max() if allowed.any() else 0.0) * rows + 1.0
    padded = np.where(allowed, cost, forbidden)

    row_potential = np.zeros(rows + 1)
    col_potential = np.zeros(cols + 1)
    row_of = np.zeros(cols + 1, dtype=np.int64)  # 1-based; 0 = free
    for r in range(1, rows + 1):
        row_of[0] = r
        current = 0
        slack = np.full(cols + 1, np.inf)
        previous = np.zeros(cols + 1, dtype=np.int64)
        done = np.zeros(cols + 1, dtype=bool)
        while True:
            done[current] = True
            row = row_of[current]
            reduced = padded[row - 1] - row_potential[row] - col_potential[1:]
            better = ~done[1:] & (reduced < slack[1:])
            slack[1:][better] = reduced[better]
            previous[1:][better] = current
            following = int(np.argmin(np.where(done, np.inf, slack)))
            delta = slack[following]
            row_potential[row_of[done]] += delta
            col_potential[done] -= delta
            slack[~done] -= delta
            current = following
            if row_of[current] == 0:
                break
        while current:
            row_of[current] = row_of[previous[current]]
            current = int(previous[current])
    return sorted(
        (int(row_of[c]) - 1, c - 1)
        for c in range(1, cols + 1)
        if row_of[c] and allowed[row_of[c] - 1, c - 1]
    )
