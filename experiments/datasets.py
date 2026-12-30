import numpy as np
import pandas as pd
from config import DATA

YEARS = 50
DAYS = 92
STATION_EDGES = [
    (11, 9),
    (9, 7),
    (21, 7),
    (7, 1),
    (19, 14),
    (14, 1),
    (26, 1),
    (23, 1),
    (28, 13),
    (13, 1),
    (32, 13),
]
ASSETS = ["eurchf", "nestle", "novartis", "roche"]
ASSET_ANCESTORS = np.eye(4, dtype=bool)
ASSET_ANCESTORS[0] = True


def load_danube():
    table = pd.read_csv(DATA / "danube" / "discharge.csv")
    stations = [int(name[1:]) for name in table.columns[1:]]
    p = len(stations)
    adjacency = np.eye(p, dtype=int)
    for parent, child in STATION_EDGES:
        adjacency[stations.index(parent), stations.index(child)] = 1
    ancestors = np.linalg.matrix_power(adjacency, p) > 0
    values = table.iloc[:, 1:].to_numpy(float)
    noise = np.random.default_rng(7).standard_normal(values.shape)
    seasons = (values * (1 + 1e-9 * noise)).reshape(YEARS, DAYS, p)
    return seasons, ancestors, stations


def load_returns():
    return pd.read_csv(DATA / "finance" / "returns.csv", parse_dates=["date"])


def return_matrix():
    return load_returns()[ASSETS].to_numpy().T
