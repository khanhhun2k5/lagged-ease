# lagged-ease

[![CI](https://github.com/khanhhun2k5/lagged-ease/actions/workflows/ci.yml/badge.svg)](https://github.com/khanhhun2k5/lagged-ease/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![License: GPL v3](https://img.shields.io/badge/license-GPLv3-blue.svg)](LICENSE)

**Causal ordering of heavy-tailed time series from their extremes.**

When a flood wave moves down a river or a shock spreads through a market, the largest observations carry information about what drives what. [EASE](https://doi.org/10.1214/20-AOS2021) (extremal ancestral search) uses them to place causes before their effects, but it compares variables at the same time point. `lagged-ease` extends EASE to time series, where an effect may arrive several steps after its cause.

This repository contains the Python package, both real datasets, and the code behind every experiment and data figure in the accompanying project report.

[Installation](#installation) · [Quick start](#quick-start) · [Method](#method) · [Results](#results) · [Reproduce](#reproduce-the-results) · [API](#api-reference) · [Limitations](#limitations)

## Highlights

- **Handles delayed effects.** A single parameter, the allowed lag `τ`, widens the comparison from one time point to the next `τ` steps. `τ = 0` gives the original EASE.
- **Exact comparisons.** Scores are compared as integer sums, so rounding cannot create or break ties. Ties are resolved uniformly at random.
- **Small.** The core is one file that depends only on NumPy.
- **Tested against the definitions.** An independent reference implementation checks the core on small samples, and 12 deliberately broken variants must all be caught by the tests.
- **Reproducible.** Every experiment has a fixed seed, and its output is stored in [`results/`](results).

## Installation

Python 3.10 or later is required.

```bash
git clone https://github.com/khanhhun2k5/lagged-ease.git
cd lagged-ease
pip install -e .
```

To run the experiments as well:

```bash
pip install -e ".[experiments]"
```

## Quick start

Here `X1` drives `X2` with a delay of one step. Without a lag, EASE puts the effect first. With `τ = 1`, it recovers the correct order.

```python
import numpy as np

from lagged_ease import causal_order, count_sums
from lagged_ease.simulation import simulate_pair

rng = np.random.default_rng(0)
X = simulate_pair(rng, n=50_000, alpha=1.0, phi=0.5, beta=2.0, delay=1)

for lag in (0, 1):
    order = causal_order(-count_sums(X, k=50, lag=lag), rng)
    print(f"lag={lag}: {order}")
```

```text
lag=0: [1, 0]
lag=1: [0, 1]
```

To use your own data, pass an array of shape `(variables, time)`. The result lists row indices, causes first.

## Method

Let $X_1,\dots,X_p$ be time series observed at $n+\tau$ time points, and let $A_j$ be the times of the $k$ largest values of $X_j$ among the first $n$.

1. **Look ahead.** Replace each series by its maximum over the next $\tau$ steps, $M_i(t)=\max\{X_i(t),\dots,X_i(t+\tau)\}$.
2. **Score each pair.** Let $D_i(t)$ be the number of times at which $M_i$ exceeds $M_i(t)$. The lagged causal tail coefficient is

$$\widehat\Gamma_{ji}(\tau)=\frac1k\sum_{t\in A_j}\Bigl(1-\frac{D_i(t)}{n}\Bigr).$$

   It is close to 1 when extremes of $X_j$ are followed, within $\tau$ steps, by extremes of $X_i$.

3. **Order the variables.** Repeatedly select the variable $i$ with the smallest $\max_{j\ne i}\widehat\Gamma_{ji}(\tau)$ among those that remain. No remaining variable strongly points to it, so it comes next.

### Choosing the parameters

| Parameter | Meaning | Guidance |
|---|---|---|
| `lag` (`τ`) | Longest delay to look for | Use at least the longest delay of a single direct effect. Too small a value can reverse the order. |
| `k` | Number of extremes | The experiments use values near `n ** 0.4`. Check how sensitive the order is to `k`. |

## Results

### Simulations

![Probability of a wrong order for two variables](figures/error_probability.png)

*Probability of a wrong order for two variables, by number of extremes `k`. (a) Same-time effects: simulations match the theoretical curve ½q(k). (b) Effects delayed by one step: with `τ = 0` and `β ≥ 1`, more extremes make EASE worse; with `τ = 1`, it is almost always right.*

On random graphs, with 200 graphs per setting and 5 datasets per graph, the share of wrong orders at `n = 10,000` is:

| Variables | Tail index `α` | EASE (`τ = 0`) | `τ` = longest edge delay | VAR(5) residuals + EASE | Random order |
|:---:|:---:|---:|---:|---:|---:|
| 4 | 1.0 | 76.2% | **0.2%** | 64.8% | 80.1% |
| 4 | 1.5 | 70.7% | **0.3%** | 62.8% | 79.9% |
| 4 | 2.5 | 72.6% | **1.0%** | 64.4% | 84.4% |
| 8 | 1.0 | 93.8% | **10.6%** | 97.8% | 99.6% |
| 8 | 1.5 | 91.9% | **11.7%** | 97.6% | 99.0% |
| 8 | 2.5 | 91.0% | **18.4%** | 95.4% | 99.7% |

An order counts as correct only if every ancestor comes before all of its descendants.

### Danube river discharge

Daily summer discharge at 12 stations, 1960–2009. The river network gives the true causal direction for 18 station pairs.

![Tail coefficients for the Danube stations](figures/danube_coefficients.png)

*With `k = 29`, allowing a lag of one day raises the number of correctly directed pairs from 10 to 15 out of 18.*

The full 12-station order remains uncertain. Across the settings tested, it is correct in 18% to 48% of bootstrap samples, against 0.2% for a random order.

### Swiss equity returns

Daily returns of EURCHF, Nestlé, Novartis and Roche, 2005–2019. With `τ = 0` and `k = 10`, the package returns the order published by Gnecco et al.: EURCHF, Novartis, Roche, Nestlé. Here a lag does not help: with two-sided extremes, at every `k` tested, `τ = 0` places EURCHF first in the largest share of bootstrap samples. That EURCHF drives the stocks is an assumption, not a known fact.

## Reproduce the results

Run everything from the repository root:

```bash
python experiments/run_all.py
```

Or run one part at a time:

| Command | Output in `results/` |
|---|---|
| `python experiments/simulations.py fixed-k` | `fixed_k.csv` |
| `python experiments/simulations.py sample-size` | `sample_size.csv` |
| `python experiments/simulations.py delayed-effect` | `delayed_effect.csv` |
| `python experiments/simulations.py random-graphs` | `random_graphs.csv` |
| `python experiments/simulations.py var-residuals` | `var_residuals.csv` |
| `python experiments/danube.py` | `danube.csv` |
| `python experiments/finance.py` | `finance.csv` |
| `python experiments/stability.py` | `stability.csv` |
| `python experiments/descriptive.py` | `danube_summary.csv`, `finance_summary.csv` |
| `python experiments/figures.py` | All files in `figures/`, drawn from `results/` and `data/` |

The scripts use up to six processes; set `LAGGED_EASE_WORKERS` to change this. Figure labels are in Vietnamese, as in the report.

## API reference

| Function | Returns |
|---|---|
| `count_sums(X, k, lag=0)` | Integer matrix with entry `(j, i)` equal to the sum of `D_i(t)` over the extreme times of `X_j`. Pass its negative to `causal_order`. |
| `tail_coefficients(X, k, lag=0)` | Matrix of estimated coefficients, with entry `(j, i)` for `j → i` |
| `causal_order(scores, rng)` | List of variable indices, causes first |
| `is_causal_order(order, ancestors)` | `True` if every ancestor precedes its descendants. `ancestors[h, j]` is `True` when `h` is an ancestor of `j` or `h == j`. |
| `shared_origin_probability(pi0, kappa, k)` | Limiting probability `q(k)` that all `k` extremes come from the shared source in the two-variable model |
| `window_max`, `exceedance_counts`, `extreme_times` | Building blocks for `M_i(t)`, `D_i(t)` and `A_j` |

`lagged_ease.simulation` provides the data generators and comparison methods used in the experiments.

## Repository layout

```text
lagged-ease/
├── src/lagged_ease/    Package: core algorithm and simulation tools
├── experiments/        One script per experiment, plus figures
├── tests/              Reference implementation, checks and mutation tests
├── data/               Danube discharge and Swiss returns
├── results/            Stored output of every experiment
└── figures/            Figures as PDF and PNG
```

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

Both commands also run on every push, on Python 3.10 and 3.13. To report a bug or suggest a change, open an [issue](https://github.com/khanhhun2k5/lagged-ease/issues).

## Limitations

- The theory assumes linear autoregressive models with non-negative effects, heavy-tailed noise with comparable tails, and no feedback between series.
- The output is an order, not a causal graph. It does not say which effects are direct.
- Many extremes are not always much evidence: with strong temporal dependence, they may all come from a few shocks. Check the stability of the order by resampling blocks of time.

## Data sources

| Dataset | Origin |
|---|---|
| [`data/danube`](data/danube) | Bavarian Environment Agency, 12 stations, June–August 1960–2009. Extracted from the files distributed with [causalXtreme](https://github.com/nicolagnecco/causalXtreme). |
| [`data/finance`](data/finance) | Daily returns distributed with [causalXtreme](https://github.com/nicolagnecco/causalXtreme). |

The original providers retain any rights in the data.

## Citation

Citation metadata for this software is in [`CITATION.cff`](CITATION.cff). Please also cite the original method:

> N. Gnecco, N. Meinshausen, J. Peters and S. Engelke. Causal discovery in heavy-tailed models. *The Annals of Statistics*, 49(3):1755–1778, 2021. [doi:10.1214/20-AOS2021](https://doi.org/10.1214/20-AOS2021)

## License

The code is released under the [GNU General Public License v3.0](LICENSE) or later.
