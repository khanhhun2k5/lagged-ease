import numpy as np
import pandas as pd
from config import save_table
from datasets import ASSETS, DAYS, YEARS, load_danube, return_matrix
from finance import transform


def hill(x, k):
    ordered = np.sort(x)[::-1]
    return k / np.log(ordered[:k] / ordered[k]).sum()


def clusters(days):
    return 1 + int((np.diff(np.sort(days)) > 1).sum())


def autocorrelation(x):
    return np.corrcoef(x[..., :-1].ravel(), x[..., 1:].ravel())[0, 1]


def danube(k=29):
    seasons, _, stations = load_danube()
    years = np.repeat(np.arange(YEARS), DAYS)
    days = np.arange(YEARS * DAYS) + 1000 * years
    rows = []
    for i, station in enumerate(stations):
        x = seasons[:, :, i]
        values = x.ravel()
        times = np.argsort(-values)[:k]
        rows.append(
            dict(
                station=station,
                mean=values.mean(),
                median=np.median(values),
                max=values.max(),
                autocorrelation=autocorrelation(x),
                tail_index=hill(values, k),
                clusters=clusters(days[times]),
                seasons=len(set(years[times])),
            )
        )
    return pd.DataFrame(rows).sort_values("station")


def finance(k=60):
    X = return_matrix()
    rows = []
    for asset, x, distance in zip(ASSETS, X, transform(X, "two_sided")):
        times = np.argsort(-distance)
        rows.append(
            dict(
                series=asset,
                mean_pct=100 * x.mean(),
                sd_pct=100 * x.std(ddof=1),
                min_pct=100 * x.min(),
                max_pct=100 * x.max(),
                autocorrelation=autocorrelation(x),
                autocorrelation_abs=autocorrelation(abs(x)),
                tail_index=hill(abs(x), k),
                clusters_10=clusters(times[:10]),
                clusters_26=clusters(times[:26]),
                clusters_60=clusters(times[:60]),
            )
        )
    return pd.DataFrame(rows)


def main():
    save_table(danube(), "danube_summary")
    save_table(finance(), "finance_summary")


if __name__ == "__main__":
    main()
