import numpy as np


def window_max(X, lag):
    n = X.shape[1] - lag
    return np.max([X[:, u : u + n] for u in range(lag + 1)], axis=0)


def exceedance_counts(Z):
    n = Z.shape[1]
    return np.stack([n - np.searchsorted(np.sort(z), z, side="right") for z in Z])


def extreme_times(X, n, k):
    Y = X[:, :n]
    top = np.argpartition(-Y, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(Y, top, 1), axis=1)
    return np.take_along_axis(top, order, 1)


def count_sums(X, k, lag=0):
    n = X.shape[1] - lag
    counts = exceedance_counts(window_max(X, lag))
    return np.stack([counts[:, times].sum(1) for times in extreme_times(X, n, k)])


def tail_coefficients(X, k, lag=0):
    return 1 - count_sums(X, k, lag) / (k * (X.shape[1] - lag))


def causal_order(scores, rng):
    remaining = list(range(len(scores)))
    order = []
    while remaining:
        worst = np.array(
            [max((scores[j, i] for j in remaining if j != i), default=0) for i in remaining]
        )
        chosen = remaining[rng.choice(np.flatnonzero(worst == worst.min()))]
        order.append(chosen)
        remaining.remove(chosen)
    return order


def is_causal_order(order, ancestors):
    return not np.tril(ancestors[np.ix_(order, order)], -1).any()


def shared_origin_probability(pi0, kappa, k):
    return pi0 * (pi0 + kappa * (1 - pi0)) ** (k - 1)
