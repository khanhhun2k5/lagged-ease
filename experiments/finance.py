from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from config import WORKERS, save_table
from datasets import ASSET_ANCESTORS, ASSETS, return_matrix

from lagged_ease import core

BLOCK = 63
REPETITIONS = 1000
SIDE_SEEDS = {"two_sided": 8, "upper": 4, "lower": 4}


def ranks(X):
    return np.argsort(np.argsort(X, axis=1, kind="stable"), axis=1, kind="stable") + 1


def transform(X, side):
    if side == "two_sided":
        return np.abs(ranks(X) - (X.shape[1] + 1) / 2).astype(float)
    return ranks(X if side == "upper" else -X).astype(float)


def paired_sums(values, windows, k):
    counts = core.exceedance_counts(windows)
    times = core.extreme_times(values, values.shape[1], k)
    return np.stack([counts[:, row].sum(1) for row in times])


def block_times(rng, n):
    blocks = -(-n // BLOCK)
    starts = rng.integers(0, n - BLOCK + 1, blocks)
    return (starts[:, None] + np.arange(BLOCK)).ravel()[:n]


def resample_two_sided(X, times, lag):
    n = len(times)
    values = np.empty((len(X), n))
    windows = np.empty((len(X), n))
    for i, x in enumerate(X):
        reference = np.sort(x[times])
        distances = []
        for u in range(lag + 1):
            shifted = x[times + u]
            left = np.searchsorted(reference, shifted, "left")
            right = np.searchsorted(reference, shifted, "right")
            distances.append(np.abs((left + right + 1) / 2 - (n + 1) / 2))
        values[i] = distances[0]
        windows[i] = np.max(distances, axis=0)
    return values, windows


def job(task):
    side, k, lag = task
    X = return_matrix()
    values = transform(X, side)
    windows = core.window_max(values, lag)
    n = windows.shape[1]
    values = values[:, :n]
    rng = np.random.default_rng([k, lag, SIDE_SEEDS[side]])
    sums = paired_sums(values, windows, k)
    order = core.causal_order(-sums, rng)
    hits = 0
    pair_hits = np.zeros(3)
    for _ in range(REPETITIONS):
        times = block_times(rng, n)
        if side == "two_sided":
            sample = paired_sums(*resample_two_sided(X, times, lag), k)
        else:
            sample = paired_sums(values[:, times], windows[:, times], k)
        hits += core.is_causal_order(core.causal_order(-sample, rng), ASSET_ANCESTORS)
        pair_hits += sample[0, 1:] < sample[1:, 0]
    row = dict(
        side=side,
        k=k,
        lag=lag,
        order=" ".join(ASSETS[i] for i in order),
        order_correct=core.is_causal_order(order, ASSET_ANCESTORS),
        pairs_correct=int((sums[0, 1:] < sums[1:, 0]).sum()),
        bootstrap_correct=hits / REPETITIONS,
    )
    for i in (1, 2, 3):
        row[f"difference_{ASSETS[i]}"] = (sums[i, 0] - sums[0, i]) / (k * n)
        row[f"bootstrap_{ASSETS[i]}"] = pair_hits[i - 1] / REPETITIONS
    return row


def main():
    tasks = [(side, k, lag) for side in SIDE_SEEDS for k in (10, 26, 60) for lag in (0, 1, 2, 3, 5)]
    with ProcessPoolExecutor(WORKERS) as pool:
        save_table(pd.DataFrame(list(pool.map(job, tasks))), "finance")


if __name__ == "__main__":
    main()
