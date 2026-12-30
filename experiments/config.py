import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
WORKERS = int(os.environ.get("LAGGED_EASE_WORKERS", max(1, min(6, (os.cpu_count() or 2) - 1))))

RESULTS.mkdir(exist_ok=True)
FIGURES.mkdir(exist_ok=True)


def save_table(table, name):
    table.to_csv(RESULTS / f"{name}.csv", index=False)
    print(f"results/{name}.csv")
    print(table.round(4).to_string(index=False, max_rows=40))
