import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from config import WORKERS, save_table

from lagged_ease import core
from lagged_ease import simulation as sim

CHUNKS = 10
METHODS = [
    "ease",
    "lag_max_delay",
    "lag_max_delay_plus_5",
    "lag_10",
    "max_rank",
    "max_rank_plus_5",
    "var5_residuals",
    "random",
]


def pair_errors(X, ks, lag, n):
    counts = core.exceedance_counts(core.window_max(X[:, : n + lag], lag))
    times = core.extreme_times(X, n, max(ks))
    forward = counts[1, times[0]].cumsum()
    backward = counts[0, times[1]].cumsum()
    same = np.cumprod(times[0] == times[1])
    return np.array(
        [
            [
                (forward[k - 1] > backward[k - 1]) + 0.5 * (forward[k - 1] == backward[k - 1]),
                same[k - 1],
            ]
            for k in ks
        ]
    )


def pair_job(task):
    case, ks, lags, repetitions, seed = task
    rng = np.random.default_rng(seed)
    total = np.zeros((len(lags), len(ks), 2))
    for _ in range(repetitions):
        X = sim.simulate_pair(
            rng,
            case["n"] + max(lags),
            case["alpha"],
            case["phi"],
            case["beta"],
            case.get("delay", 0),
            case.get("psi", 0.0),
        )
        for i, lag in enumerate(lags):
            total[i] += pair_errors(X, ks, lag, case["n"])
    return total


def run_pairs(cases, repetitions):
    size = repetitions // CHUNKS
    tasks = [
        (case, ks, lags, size, [7, i, chunk])
        for i, (case, ks, lags) in enumerate(cases)
        for chunk in range(CHUNKS)
    ]
    with ProcessPoolExecutor(WORKERS) as pool:
        totals = list(pool.map(pair_job, tasks))
    rows = []
    for i, (case, ks, lags) in enumerate(cases):
        mean = np.sum(totals[i * CHUNKS : (i + 1) * CHUNKS], 0) / (size * CHUNKS)
        for a, lag in enumerate(lags):
            for b, k in enumerate(ks):
                rows.append(
                    dict(
                        **case,
                        lag=lag,
                        k=k,
                        repetitions=repetitions,
                        error=mean[a, b, 0],
                        same_times=mean[a, b, 1],
                    )
                )
    table = pd.DataFrame(rows)
    pi0 = table.beta**table.alpha / (1 + table.beta**table.alpha)
    table["q"] = core.shared_origin_probability(pi0, table.phi**table.alpha, table.k)
    return table


def fixed_k():
    ks = [1, 2, 3, 5, 8, 12, 16, 20, 30]
    cases = [
        (dict(n=20000, alpha=1.0, phi=phi, beta=3.0, psi=0.0), ks, [0, 2])
        for phi in (0.0, 0.5, 0.8)
    ]
    cases.append((dict(n=20000, alpha=1.0, phi=0.5, beta=3.0, psi=0.5), ks, [0, 3]))
    save_table(run_pairs(cases, 4000), "fixed_k")


def sample_size():
    cases = [
        (dict(n=n, alpha=alpha, phi=0.5 ** (1 / alpha), beta=3 ** (1 / alpha)), [5, 10], [0])
        for alpha in (1.0, 2.0, 3.0)
        for n in (1000, 10000, 100000)
    ]
    save_table(run_pairs(cases, 2000), "sample_size")


def delayed_effect():
    cases = [
        (
            dict(n=50000, alpha=1.0, phi=0.5, beta=beta, delay=1),
            [3, 5, 10, 20, 50, 100, 200],
            [0, 1],
        )
        for beta in (0.25, 1.0, 2.0)
    ]
    save_table(run_pairs(cases, 1500), "delayed_effect")


def graph_job(task):
    p, alpha, graph, repetitions = task
    rng = np.random.default_rng([11, p, int(10 * alpha), graph])
    edges, phi, ancestors, max_delay = sim.random_graph(p, rng)
    rows = []
    for n in (1000, 10000):
        k = int(n**0.4)
        errors = np.zeros(len(METHODS))
        for _ in range(repetitions):
            X = sim.simulate_graph(rng, edges, phi, p, n + 20, alpha)
            scores = [
                -core.count_sums(X[:, : n + lag], k, lag)
                for lag in (0, max_delay, max_delay + 5, 10)
            ]
            scores += [
                np.round(sim.max_rank_scores(X[:, : n + lag], k, lag), 12)
                for lag in (max_delay, max_delay + 5)
            ]
            scores.append(-core.count_sums(sim.var_residuals(X[:, : n + 5], 5), k))
            orders = [core.causal_order(score, rng) for score in scores]
            orders.append(list(rng.permutation(p)))
            errors += [not core.is_causal_order(order, ancestors) for order in orders]
        rows.append(
            dict(
                p=p,
                alpha=alpha,
                n=n,
                k=k,
                graph=graph,
                max_delay=max_delay,
                **dict(zip(METHODS, errors / repetitions)),
            )
        )
    return rows


def random_graphs():
    tasks = [
        (p, alpha, graph, 5) for p in (4, 8) for alpha in (1.0, 1.5, 2.5) for graph in range(200)
    ]
    with ProcessPoolExecutor(WORKERS) as pool:
        rows = [row for block in pool.map(graph_job, tasks, chunksize=5) for row in block]
    save_table(pd.DataFrame(rows), "random_graphs")


def residuals():
    rows = []
    for name, keep_delay in (("instantaneous", False), ("delays_0_to_2", True)):
        errors = []
        for graph in range(100):
            rng = np.random.default_rng([5, graph])
            edges, phi, ancestors, _ = sim.random_graph(4, rng)
            edges = [(i, j, delay if keep_delay else 0, beta) for i, j, delay, beta in edges]
            X = sim.simulate_graph(rng, edges, phi, 4, 10000, 1.5)
            order = core.causal_order(-core.count_sums(sim.var_residuals(X, 5), 39), rng)
            errors.append(not core.is_causal_order(order, ancestors))
        rows.append(dict(effects=name, error=np.mean(errors)))
    save_table(pd.DataFrame(rows), "var_residuals")


EXPERIMENTS = {
    "fixed-k": fixed_k,
    "sample-size": sample_size,
    "delayed-effect": delayed_effect,
    "random-graphs": random_graphs,
    "var-residuals": residuals,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("experiment", nargs="*", metavar="experiment")
    names = parser.parse_args().experiment or list(EXPERIMENTS)
    unknown = set(names) - set(EXPERIMENTS)
    if unknown:
        parser.error(f"choose from: {', '.join(EXPERIMENTS)}")
    for name in names:
        EXPERIMENTS[name]()
