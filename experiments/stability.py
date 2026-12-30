from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from config import save_table
from danube import season_sums
from datasets import ASSET_ANCESTORS, ASSETS, DAYS, YEARS, load_danube, return_matrix
from finance import block_times, paired_sums, resample_two_sided, transform

from lagged_ease import core

REPETITIONS = 2000


def order_of(sums, rng):
    return tuple(int(i) for i in core.causal_order(-sums, rng))


def summarize(dataset, lag, k, original, samples, ancestors, names):
    frequencies = Counter(samples)
    total = len(samples)
    top, top_count = frequencies.most_common(1)[0]
    share = frequencies[original] / total
    first, second = np.triu_indices(len(original), 1)
    reference = np.argsort(original)
    agreement = np.mean(
        [
            ((position[first] < position[second]) == (reference[first] < reference[second])).mean()
            for position in map(np.argsort, samples)
        ]
    )
    return dict(
        dataset=dataset,
        lag=lag,
        k=k,
        repetitions=total,
        order=" ".join(str(names[i]) for i in original),
        order_correct=core.is_causal_order(list(original), ancestors),
        stability=share,
        standard_error=(share * (1 - share) / total) ** 0.5,
        distinct_orders=len(frequencies),
        most_common_order=" ".join(str(names[i]) for i in top),
        most_common_share=top_count / total,
        pair_agreement=agreement,
        bootstrap_correct=np.mean([core.is_causal_order(list(o), ancestors) for o in samples]),
        same_first=np.mean([o[0] == original[0] for o in samples]),
    )


def danube(lag=2):
    seasons, ancestors, stations = load_danube()
    k = int((YEARS * (DAYS - lag)) ** 0.4)
    rng = np.random.default_rng(11)
    original = order_of(season_sums(seasons, lag, k), rng)
    samples = [
        order_of(season_sums(seasons[rng.integers(0, YEARS, YEARS)], lag, k), rng)
        for _ in range(REPETITIONS)
    ]
    return summarize("danube", lag, k, original, samples, ancestors, stations)


def finance(lag=0):
    X = return_matrix()
    values = transform(X, "two_sided")
    windows = core.window_max(values, lag)
    n = windows.shape[1]
    k = int(n**0.4) // 2 * 2
    rng = np.random.default_rng(12)
    original = order_of(paired_sums(values[:, :n], windows, k), rng)
    samples = [
        order_of(paired_sums(*resample_two_sided(X, block_times(rng, n), lag), k), rng)
        for _ in range(REPETITIONS)
    ]
    return summarize("finance", lag, k, original, samples, ASSET_ANCESTORS, ASSETS)


def main():
    with ProcessPoolExecutor(2) as pool:
        jobs = [pool.submit(danube), pool.submit(finance)]
        save_table(pd.DataFrame([job.result() for job in jobs]), "stability")


if __name__ == "__main__":
    main()
