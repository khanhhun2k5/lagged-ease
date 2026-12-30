import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments"))

from datasets import ASSETS, load_danube, return_matrix
from finance import paired_sums, ranks, transform

from lagged_ease import core


def test_two_sided_order_matches_gnecco_et_al():
    values = transform(return_matrix(), "two_sided")
    order = core.causal_order(-paired_sums(values, values, 10), np.random.default_rng(0))
    assert [ASSETS[i] for i in order] == ["eurchf", "novartis", "roche", "nestle"]


def test_two_sided_coefficients_match_original_definition():
    X = return_matrix()
    n = X.shape[1]
    rank = ranks(X)
    distance = 2 * np.abs(rank - (n + 1) / 2)
    values = transform(X, "two_sided")
    for k in (10, 26, 60):
        tails = (rank > n - k // 2) | (rank <= k // 2)
        original = np.array([[distance[i, tails[j]].sum() for i in range(4)] for j in range(4)])
        difference = original / (k * n) - (1 - paired_sums(values, values, k) / (k * n))
        assert np.abs(difference[~np.eye(4, dtype=bool)]).max() < 1 / n + 1e-12


def test_danube_graph_has_18_ancestral_pairs():
    seasons, ancestors, stations = load_danube()
    assert seasons.shape == (50, 92, 12)
    assert ancestors.sum() - len(stations) == 18


def test_stored_simulations_follow_theory():
    table = pd.read_csv(ROOT / "results" / "fixed_k.csv")
    table = table[table.psi == 0]
    assert (table.error - table.q / 2).abs().max() < 0.02
