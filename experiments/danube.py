from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from config import WORKERS, save_table
from datasets import YEARS, load_danube

from lagged_ease import core

REPETITIONS = 500


def season_sums(seasons, lag, k):
    days = seasons.shape[1] - lag
    windows = np.concatenate([core.window_max(season.T, lag) for season in seasons], 1)
    values = np.concatenate([season.T[:, :days] for season in seasons], 1)
    counts = core.exceedance_counts(windows)
    times = core.extreme_times(values, values.shape[1], k)
    return np.stack([counts[:, row].sum(1) for row in times])


def job(task):
    k, lag = task
    seasons, ancestors, stations = load_danube()
    p = len(stations)
    pairs = [(a, i) for a in range(p) for i in range(p) if a != i and ancestors[a, i]]
    rng = np.random.default_rng([k, lag])
    sums = season_sums(seasons, lag, k)
    correct = [sums[a, i] < sums[i, a] for a, i in pairs]
    full_correct = core.is_causal_order(core.causal_order(-sums, rng), ancestors)
    hits = 0
    pair_hits = np.zeros(len(pairs))
    for _ in range(REPETITIONS):
        sample = season_sums(seasons[rng.integers(0, YEARS, YEARS)], lag, k)
        hits += core.is_causal_order(core.causal_order(-sample, rng), ancestors)
        pair_hits += [sample[a, i] < sample[i, a] for a, i in pairs]
    share = hits / REPETITIONS
    return dict(
        k=k,
        lag=lag,
        order_correct=full_correct,
        pairs_correct=sum(correct),
        bootstrap_correct=share,
        standard_error=(share * (1 - share) / REPETITIONS) ** 0.5,
        pairs_above_90=int((pair_hits / REPETITIONS > 0.9).sum()),
        pairs_below_10=int((pair_hits / REPETITIONS < 0.1).sum()),
        wrong_pairs=" ".join(
            f"{stations[a]}>{stations[i]}" for (a, i), ok in zip(pairs, correct) if not ok
        ),
    )


def main():
    tasks = [(k, lag) for k in (20, 29, 40) for lag in (0, 1, 2, 3, 5)]
    with ProcessPoolExecutor(WORKERS) as pool:
        save_table(pd.DataFrame(list(pool.map(job, tasks))), "danube")


if __name__ == "__main__":
    main()
