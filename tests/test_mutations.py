import numpy as np
import pytest
from checks import CHECKS

from lagged_ease import core

window_max = core.window_max
extreme_times = core.extreme_times
count_sums = core.count_sums
causal_order = core.causal_order


class FirstChoice:
    @staticmethod
    def choice(options):
        return options[0]


MUTANTS = {
    "window_one_step_short": (
        "window_max",
        lambda X, lag: window_max(X, max(lag - 1, 0))[:, : X.shape[1] - lag],
    ),
    "window_looks_backward": (
        "window_max",
        lambda X, lag: np.max(
            [np.roll(X, u, 1)[:, : X.shape[1] - lag] for u in range(lag + 1)], axis=0
        ),
    ),
    "weak_inequality": (
        "exceedance_counts",
        lambda Z: np.stack([len(z) - np.searchsorted(np.sort(z), z, side="left") for z in Z]),
    ),
    "one_extra_extreme": (
        "extreme_times",
        lambda X, n, k: extreme_times(X, n, min(k + 1, n)),
    ),
    "extremes_beyond_sample": (
        "extreme_times",
        lambda X, n, k: np.minimum(extreme_times(X, X.shape[1], k), n - 1),
    ),
    "extremes_unsorted": (
        "extreme_times",
        lambda X, n, k: np.sort(extreme_times(X, n, k), 1),
    ),
    "transposed_sums": (
        "count_sums",
        lambda X, k, lag=0: count_sums(X, k, lag).T,
    ),
    "largest_score_first": (
        "causal_order",
        lambda scores, rng: causal_order(-np.asarray(scores), rng),
    ),
    "ties_not_random": (
        "causal_order",
        lambda scores, rng: causal_order(scores, FirstChoice),
    ),
    "reversed_order": (
        "causal_order",
        lambda scores, rng: causal_order(scores, rng)[::-1],
    ),
    "wrong_triangle": (
        "is_causal_order",
        lambda order, ancestors: not np.triu(ancestors[np.ix_(order, order)], 1).any(),
    ),
    "wrong_exponent": (
        "shared_origin_probability",
        lambda pi0, kappa, k: pi0 * (pi0 + kappa * (1 - pi0)) ** k,
    ),
}


def survives(check):
    try:
        check()
    except Exception:
        return False
    return True


@pytest.mark.parametrize("name", MUTANTS)
def test_mutant_is_detected(name, monkeypatch):
    function, replacement = MUTANTS[name]
    monkeypatch.setattr(core, function, replacement)
    assert not all(survives(check) for check in CHECKS)
