import matplotlib

matplotlib.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from config import FIGURES, RESULTS
from danube import season_sums
from datasets import ASSETS, DAYS, YEARS, load_danube, load_returns
from matplotlib.ticker import FuncFormatter, MultipleLocator, NullFormatter

from lagged_ease import core

BLUE = "#0F4D92"
LIGHT_BLUE = "#3775BA"
RED = "#B64342"
TEAL = "#42949E"
VIOLET = "#9A4D8E"
GRAY = "#767676"

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "TeX Gyre Termes", "DejaVu Serif"],
        "mathtext.fontset": "stix",
        "font.size": 10.5,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titlesize": 10.5,
        "legend.frameon": False,
        "legend.fontsize": 9.5,
        "pdf.fonttype": 42,
    }
)


def math_number(value):
    return f"{value:g}".replace(".", "{,}")


DECIMAL = FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",").replace("-", "−"))
THOUSANDS = FuncFormatter(lambda v, _: f"{v:,.0f}".replace(",", "."))


def save(figure, name):
    figure.savefig(FIGURES / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    figure.savefig(FIGURES / f"{name}.png", bbox_inches="tight", pad_inches=0.08, dpi=200)
    plt.close(figure)
    print(f"figures/{name}")


def error_probability():
    fixed = pd.read_csv(RESULTS / "fixed_k.csv").query("psi == 0")
    delayed = pd.read_csv(RESULTS / "delayed_effect.csv")
    figure, (a, b) = plt.subplots(1, 2, figsize=(6.3, 3.2), layout="constrained")
    ks = np.arange(1, 31)
    labels = ((0.0, GRAY, 13.5, 0.0022), (0.5, LIGHT_BLUE, 20.5, 0.045), (0.8, BLUE, 23, 0.17))
    for phi, color, x, y in labels:
        a.plot(ks, core.shared_origin_probability(0.75, phi, ks) / 2, color=color, lw=1.5)
        align = "right" if phi == 0 else "left"
        a.text(x, y, rf"$\varphi={math_number(phi)}$", color=color, ha=align)
        for lag, marker, face, size in ((0, "o", color, 4), (2, "s", "none", 6.5)):
            rows = fixed[(fixed.phi == phi) & (fixed.lag == lag) & (fixed.error > 0.0015)]
            a.plot(rows.k, rows.error, marker, ms=size, mfc=face, mec=color, mew=0.9, ls="")
    a.plot([], [], "-", color="k", lw=1.2, label=r"lý thuyết $\frac{1}{2}q(k)$")
    a.plot([], [], "o", ms=4, color="k", label=r"mô phỏng, $\tau=0$")
    a.plot([], [], "s", ms=6.5, mfc="none", color="k", label=r"mô phỏng, $\tau=2$")
    a.set_yscale("log")
    a.set(
        ylim=(0.001, 4),
        yticks=[0.001, 0.01, 0.1, 1],
        xlim=(0, 31),
        xlabel="số cực trị $k$",
        ylabel="xác suất xếp sai",
        title="(a) Tác động cùng thời điểm",
    )
    a.yaxis.set_major_formatter(DECIMAL)
    a.yaxis.set_minor_formatter(NullFormatter())
    a.legend(loc="upper right", handlelength=1.3, borderaxespad=0, labelspacing=0.2)

    for beta, color, marker in ((2.0, RED, "o"), (1.0, VIOLET, "s"), (0.25, TEAL, "^")):
        rows = delayed[(delayed.lag == 0) & (delayed.beta == beta)]
        label = rf"$\tau=0$, $\beta={math_number(beta)}$"
        b.plot(rows.k, rows.error, "-" + marker, ms=4, color=color, lw=1.3, label=label)
    rows = delayed[delayed.lag == 1].groupby("k").error.max()
    b.plot(
        rows.index,
        rows.values,
        "--D",
        ms=3.5,
        color="k",
        lw=1.3,
        label=r"$\tau=1$, cả ba $\beta$",
        clip_on=False,
        zorder=5,
    )
    b.set_xscale("log")
    b.set_xticks([3, 10, 30, 100, 200])
    b.xaxis.set_major_formatter(DECIMAL)
    b.xaxis.set_minor_formatter(NullFormatter())
    b.yaxis.set_major_formatter(DECIMAL)
    b.set(ylim=(0, 1.03), xlabel="số cực trị $k$", title="(b) Tác động trễ một bước")
    b.legend(loc="center right", bbox_to_anchor=(1.02, 0.53), borderaxespad=0, labelspacing=0.2)
    save(figure, "error_probability")


def random_graphs():
    table = pd.read_csv(RESULTS / "random_graphs.csv")
    methods = [
        ("ease", r"EASE gốc ($\tau=0$)", RED, "o"),
        ("lag_max_delay", r"$\tau=d^*$", BLUE, "s"),
        ("lag_max_delay_plus_5", r"$\tau=d^*+5$", LIGHT_BLUE, "D"),
        ("max_rank", r"hệ số dùng $F_i$, $\tau=d^*$", TEAL, "^"),
    ]
    figure, axes = plt.subplots(1, 2, figsize=(6.3, 3.2), sharey=True, layout="constrained")
    base = np.repeat(np.arange(3) * 2.6, 2) + np.tile([0, 1], 3)
    for axis, p in zip(axes, (4, 8)):
        for m, (column, label, color, marker) in enumerate(methods):
            stats = table[table.p == p].groupby(["alpha", "n"])[column].agg(["mean", "sem"])
            x = base + (m - 1.5) * 0.14
            y = stats["mean"].to_numpy()
            for i in (0, 2, 4):
                axis.plot(x[i : i + 2], y[i : i + 2], color=color, lw=0.9, alpha=0.6)
            interval = 1.96 * stats["sem"]
            axis.errorbar(x, y, interval, fmt=marker, ms=3.8, color=color, lw=0.9, label=label)
        axis.set_xticks(base, ["$10^3$", "$10^4$"] * 3)
        axis.set_title(f"$p={p}$")
        axis.set_xlabel("số quan sát $n$", labelpad=20)
        axis.set_ylim(-0.01, 1.02)
        axis.yaxis.set_major_formatter(DECIMAL)
        for i, alpha in enumerate((1, 1.5, 2.5)):
            axis.text(
                i * 2.6 + 0.5,
                -0.14,
                rf"$\alpha={math_number(alpha)}$",
                ha="center",
                va="top",
                transform=axis.get_xaxis_transform(),
            )
    axes[0].set_ylabel("tỷ lệ xếp sai")
    figure.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside upper center",
        ncols=4,
        handletextpad=0.3,
        columnspacing=1.2,
    )
    save(figure, "random_graphs")


def flood_2002(seasons, stations, k=29):
    year = 2002 - 1960
    names = {11: "11 (Iller)", 9: "9 (Danube)", 7: "7 (Danube)", 1: "1 (Danube)"}
    days = np.arange(1, 32)
    figure, axes = plt.subplots(4, 1, figsize=(6.0, 3.5), sharex=True, layout="constrained")
    for axis, (station, name) in zip(axes, names.items()):
        x = seasons[:, :, stations.index(station)]
        august = x[year, 61:]
        extreme = august > np.sort(x.ravel())[-k - 1]
        peak = august.argmax()
        axis.plot(days, august, color=BLUE, lw=1.3)
        axis.plot(days[extreme], august[extreme], "o", ms=4.5, color=RED, clip_on=False, zorder=5)
        axis.axvline(days[peak], color=GRAY, lw=0.8, ls="--")
        axis.set_ylim(0, august.max() * 1.12)
        axis.yaxis.set_major_formatter(THOUSANDS)
        axis.locator_params(axis="y", nbins=3)
        axis.text(0.01, 0.93, f"Trạm {name}", transform=axis.transAxes, va="top")
        axis.text(
            days[peak] + 0.4,
            august.max() * 1.1,
            f"đỉnh: ngày {days[peak]}",
            va="top",
            fontsize=9.5,
            color=GRAY,
        )
    axes[-1].set(xlim=(1, 31), xticks=[1, 5, 10, 15, 20, 25, 30], xlabel="ngày trong tháng 8/2002")
    figure.supylabel("lưu lượng (m$^3$/s)", fontsize=10.5)
    save(figure, "flood_2002")


def returns():
    table = load_returns()
    removal = pd.Timestamp("2015-01-15")
    figure, axes = plt.subplots(4, 1, figsize=(6.0, 3.6), sharex=True, layout="constrained")
    for axis, asset, title in zip(axes, ASSETS, ("EURCHF", "Nestlé", "Novartis", "Roche")):
        axis.axvspan(pd.Timestamp("2011-09-06"), removal, color="0.9", lw=0)
        axis.plot(table.date, 100 * table[asset], color=BLUE, lw=0.5)
        shock = 100 * table.loc[table.date == removal, asset].iloc[0]
        axis.plot([removal], [shock], "o", ms=4.5, color=RED, zorder=5)
        axis.set_ylim(-16, 14)
        axis.yaxis.set_major_locator(MultipleLocator(10))
        axis.yaxis.set_major_formatter(DECIMAL)
        axis.text(0.01, 0.97, title, transform=axis.transAxes, va="top")
    axes[-1].set_xlim(table.date.min(), table.date.max())
    axes[-1].xaxis.set_major_locator(mdates.YearLocator(2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    figure.supylabel("lợi suất ngày (%)", fontsize=10.5)
    save(figure, "returns")


def danube_coefficients(seasons, ancestors, stations, k=29):
    order = [stations.index(s) for s in (11, 9, 21, 7, 19, 14, 28, 32, 13, 23, 26, 1)]
    labels = [stations[i] for i in order]
    figure, axes = plt.subplots(1, 2, figsize=(6.3, 3.75), sharey=True, layout="constrained")
    for axis, lag, panel in zip(axes, (0, 1), "ab"):
        sums = season_sums(seasons, lag, k)
        scores = (1 - sums / (k * YEARS * (DAYS - lag)))[np.ix_(order, order)]
        np.fill_diagonal(scores, np.nan)
        image = axis.imshow(scores, cmap="Blues", vmin=0.6, vmax=1)
        correct = 0
        for row, j in enumerate(order):
            for column, i in enumerate(order):
                if j == i or not ancestors[j, i]:
                    continue
                ok = sums[j, i] < sums[i, j]
                correct += ok
                axis.plot(
                    column,
                    row,
                    "o" if ok else "X",
                    ms=4 if ok else 7,
                    color="w" if ok else RED,
                    mec="k" if ok else "w",
                    mew=0.5,
                )
        axis.set_xticks(range(12), labels, fontsize=9)
        axis.set_yticks(range(12), labels, fontsize=9)
        axis.tick_params(length=0)
        axis.spines[:].set_visible(False)
        axis.set_title(rf"({panel}) $\tau={lag}$: {correct} trên 18 cặp đúng chiều")
        axis.set_xlabel("trạm $i$")
    axes[0].set_ylabel("trạm $j$")
    handles = [
        plt.Line2D(
            [], [], marker=marker, ls="", ms=size, color=face, mec=edge, mew=0.5, label=label
        )
        for marker, size, face, edge, label in (
            ("o", 4, "w", "k", "cặp đúng chiều"),
            ("X", 7, RED, "w", "cặp sai chiều"),
        )
    ]
    bar = figure.colorbar(image, ax=axes, shrink=0.75, pad=0.02, format=DECIMAL)
    bar.set_label(r"$\widehat{\Gamma}_{ji}(\tau)$")
    bar.outline.set_visible(False)
    figure.legend(handles=handles, loc="outside lower center", ncols=2)
    save(figure, "danube_coefficients")


def bootstrap():
    danube = pd.read_csv(RESULTS / "danube.csv")
    finance = pd.read_csv(RESULTS / "finance.csv").query("side == 'two_sided'")
    panels = (
        (danube, 500, (20, 29, 40), 1 / 576, "(a) Sông Danube"),
        (finance, 1000, (10, 26, 60), 0.25, "(b) Lợi suất tài chính"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(6.3, 2.9), sharey=True, layout="constrained")
    for axis, (table, repetitions, ks, chance, title) in zip(axes, panels):
        for k, color, marker, shift in zip(ks, (TEAL, LIGHT_BLUE, BLUE), "^so", (-0.06, 0, 0.06)):
            rows = table[table.k == k].sort_values("lag")
            share = rows.bootstrap_correct
            axis.errorbar(
                rows.lag + shift,
                100 * share,
                196 * np.sqrt(share * (1 - share) / repetitions),
                color=color,
                marker=marker,
                ms=4.5,
                lw=1.3,
                elinewidth=0.9,
                label=f"$k={k}$",
            )
        axis.axhline(100 * chance, color=GRAY, lw=0.9, ls="--", label="ngẫu nhiên")
        axis.set(
            xticks=[0, 1, 2, 3, 5],
            ylim=(-2, 102),
            xlabel=r"độ trễ cho phép $\tau$ (ngày)",
            title=title,
        )
    shared = dict(ncols=2, columnspacing=1, handlelength=1.6)
    axes[0].legend(loc="upper right", **shared)
    axes[1].legend(loc="lower left", bbox_to_anchor=(0, 0.27), **shared)
    axes[0].set_ylabel("tỷ lệ thứ tự đúng (%)")
    save(figure, "bootstrap")


def main():
    seasons, ancestors, stations = load_danube()
    error_probability()
    random_graphs()
    flood_2002(seasons, stations)
    returns()
    danube_coefficients(seasons, ancestors, stations)
    bootstrap()


if __name__ == "__main__":
    main()
