import numpy as np
from scipy.signal import lfilter

from . import core

BURN_IN = 200


def pareto(rng, alpha, size):
    return rng.random(size) ** (-1 / alpha)


def autoregression(noise, phi):
    return lfilter([1.0], [1.0, -phi], noise)


def simulate_pair(rng, n, alpha, phi, beta, delay=0, psi=0.0):
    noise = pareto(rng, alpha, (2, n + BURN_IN))
    x = autoregression(noise[0], phi)
    y = noise[1].copy()
    y[delay:] += beta * x[: n + BURN_IN - delay]
    return np.stack([x, autoregression(y, psi)])[:, BURN_IN:]


def random_graph(p, rng):
    while True:
        edges = [
            (i, j, int(rng.integers(0, 3)), rng.uniform(0.5, 1.5))
            for i in range(p)
            for j in range(i + 1, p)
            if rng.random() < min(0.5, 3 / (p - 1))
        ]
        if edges:
            break
    ancestors = np.eye(p, dtype=bool)
    for i, j, _, _ in sorted(edges, key=lambda edge: edge[1]):
        ancestors[:, j] |= ancestors[:, i]
    phi = rng.uniform(0, 0.7, p)
    return edges, phi, ancestors, max(delay for _, _, delay, _ in edges)


def simulate_graph(rng, edges, phi, p, n, alpha):
    noise = pareto(rng, alpha, (p, n + BURN_IN))
    X = np.zeros_like(noise)
    for j in range(p):
        total = noise[j].copy()
        for i, child, delay, beta in edges:
            if child == j:
                total[delay:] += beta * X[i, : n + BURN_IN - delay]
        X[j] = autoregression(total, phi[j])
    return X[:, BURN_IN:]


def var_residuals(X, order):
    length = X.shape[1]
    lagged = [X[:, order - u : length - u] for u in range(1, order + 1)]
    design = np.vstack([np.ones(length - order), *lagged]).T
    target = X[:, order:]
    coefficients = np.linalg.lstsq(design, target.T, rcond=None)[0]
    return target - (design @ coefficients).T


def max_rank_scores(X, k, lag):
    n = X.shape[1] - lag
    ranks = core.window_max(1 - core.exceedance_counts(X) / X.shape[1], lag)
    return np.stack([ranks[:, times].mean(1) for times in core.extreme_times(X, n, k)])
