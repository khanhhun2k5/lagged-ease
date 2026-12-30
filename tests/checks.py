from fractions import Fraction
from itertools import permutations, product

import numpy as np
from reference import observed_distribution, reference_distribution, reference_sums

from lagged_ease import core


def matches_reference(X, k, lag):
    X = np.array(X, float)
    n = X.shape[1] - lag
    sums, _, extremes = reference_sums(X.tolist(), k, lag)
    assert core.count_sums(X, k, lag).tolist() == sums
    expected = [[float(1 - Fraction(value, k * n)) for value in row] for row in sums]
    np.testing.assert_allclose(core.tail_coefficients(X, k, lag), expected, atol=1e-12)
    for j, times in enumerate(core.extreme_times(X, n, k)):
        assert sorted(times.tolist()) == extremes[j]
        assert (np.diff(X[j, times]) < 0).all()


def check_exhaustive_small_samples():
    orders = list(permutations(range(5)))
    for x in orders:
        for y in orders[::7]:
            for lag in range(4):
                for k in range(1, 5 - lag + 1):
                    matches_reference([x, y], k, lag)


def check_random_samples():
    rng = np.random.default_rng(1)
    for _ in range(300):
        p, n, lag = rng.integers(2, 6), rng.integers(3, 25), int(rng.integers(0, 5))
        matches_reference(rng.standard_cauchy((p, n + lag)), int(rng.integers(1, n + 1)), lag)


def check_order_distribution():
    for values in product(range(3), repeat=6):
        scores = np.full((3, 3), 9)
        scores[~np.eye(3, dtype=bool)] = values
        observed = observed_distribution(core.causal_order, scores)
        assert observed == reference_distribution(scores.tolist())


def check_population_recovery():
    rng = np.random.default_rng(2)
    for _ in range(300):
        p = int(rng.integers(2, 7))
        weights = np.triu(rng.random((p, p)) < 0.5, 1) * rng.uniform(0.5, 1.5, (p, p))
        effects = np.linalg.inv(np.eye(p) - weights)
        shuffle = rng.permutation(p)
        effects = effects[np.ix_(shuffle, shuffle)]
        ancestors = effects > 1e-12
        scores = np.array(
            [
                [
                    0.5
                    + 0.5
                    * effects[ancestors[:, j] & ancestors[:, i], j].sum()
                    / effects[:, j].sum()
                    for i in range(p)
                ]
                for j in range(p)
            ]
        )
        order = core.causal_order(np.round(scores, 12), rng)
        position = {node: place for place, node in enumerate(order)}
        assert all(
            position[h] < position[j]
            for h in range(p)
            for j in range(p)
            if h != j and ancestors[h, j]
        )
        assert core.is_causal_order(order, ancestors)
        assert core.is_causal_order(order[::-1], ancestors) == (ancestors.sum() == p)


def check_worked_example():
    rng = np.random.default_rng(0)
    without_lag = np.array([[1, 0.75, 0.75], [0.9, 1, 1], [0.786, 0.857, 1]])
    with_lag = np.array([[1, 1, 1], [0.9, 1, 1], [0.786, 0.857, 1]])
    assert core.causal_order(without_lag, rng) == [1, 2, 0]
    assert core.causal_order(with_lag, rng) == [0, 1, 2]


def check_equal_extreme_times():
    rng = np.random.default_rng(3)
    for _ in range(500):
        n, lag, k = 12, int(rng.integers(0, 4)), int(rng.integers(1, 5))
        times = rng.choice(n, k, False)
        X = rng.random((2, n + lag))
        for i in range(2):
            X[i, times] = 2 + np.sort(rng.random(k))[::-1]
        sums = core.count_sums(X, k, lag)
        assert sums[0, 1] == sums[1, 0]


def delayed_model(rng):
    p, horizon = int(rng.integers(3, 7)), 60
    edges = [
        (i, j, int(rng.integers(0, 3)), rng.uniform(0.5, 1.5))
        for i in range(p)
        for j in range(i + 1, p)
        if rng.random() < 0.5
    ]
    phi = rng.uniform(0, 0.7, p) * (rng.random(p) < 0.5)
    response = np.zeros((p, p, horizon))
    for step in range(horizon):
        for j in range(p):
            response[j, j, step] += step == 0
            if step:
                response[:, j, step] += phi[j] * response[:, j, step - 1]
            for i, child, delay, beta in edges:
                if child == j and step >= delay:
                    response[:, j, step] += beta * response[:, i, step - delay]
    return response, max([delay for _, _, delay, _ in edges], default=0)


def population_scores(response, lag):
    p, half = len(response), response.shape[2] // 2
    scores = np.ones((p, p))
    for j in range(p):
        weights = response[:, j, :half]
        for i in range(p):
            if i == j:
                continue
            shared = np.array(
                [
                    [
                        response[h, j, step] > 0 and response[h, i, step : step + lag + 1].max() > 0
                        for step in range(half)
                    ]
                    for h in range(p)
                ]
            )
            scores[j, i] = 0.5 + 0.5 * weights[shared].sum() / weights.sum()
    return np.round(scores, 9)


def check_maximum_edge_delay_is_sufficient():
    rng = np.random.default_rng(4)
    failures_without_lag = 0
    for _ in range(150):
        response, max_delay = delayed_model(rng)
        shuffle = rng.permutation(len(response))
        grid = np.ix_(shuffle, shuffle)
        ancestors = (response.sum(2) > 0)[grid]
        order = core.causal_order(population_scores(response, max_delay)[grid], rng)
        assert core.is_causal_order(order, ancestors)
        order = core.causal_order(population_scores(response, 0)[grid], rng)
        failures_without_lag += not core.is_causal_order(order, ancestors)
    assert failures_without_lag > 0


def check_shared_origin_formula():
    for pi0, kappa in (
        (Fraction(3, 4), Fraction(1, 2)),
        (Fraction(1, 3), Fraction(4, 5)),
        (Fraction(9, 10), Fraction(0)),
    ):
        renewal = [Fraction(1)]
        for y in range(1, 9):
            renewal.append(
                pi0
                * sum(
                    ((1 - kappa) * kappa ** (z - 1) if kappa else Fraction(z == 1)) * renewal[y - z]
                    for z in range(1, y + 1)
                )
            )
        for k in range(1, 9):
            expected = float(1 - (1 - pi0) * sum(renewal[:k]))
            actual = core.shared_origin_probability(float(pi0), float(kappa), k)
            assert abs(expected - actual) < 1e-12


CHECKS = [
    check_worked_example,
    check_shared_origin_formula,
    check_random_samples,
    check_order_distribution,
    check_population_recovery,
    check_equal_extreme_times,
    check_maximum_edge_delay_is_sufficient,
    check_exhaustive_small_samples,
]
