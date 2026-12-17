# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hydro-Québec
"""Loaders, metrics and plotting helpers shared by the analysis notebooks."""

import io
import json
import urllib.request
from collections.abc import Callable
from functools import partial
from pathlib import Path

import geopandas as gpd
import matplotlib.patheffects as pe
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.axes import Axes
from matplotlib.colors import to_rgba
from matplotlib.figure import Figure
from matplotlib.ticker import FixedLocator, FuncFormatter
from scipy.stats import rankdata, wilcoxon

ANALYSIS = Path(__file__).resolve().parent
ROOT = ANALYSIS.parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ANALYSIS / "figures"
NE_URL = "https://naciscdn.org/naturalearth/{}/cultural/{}.zip"


MODELS = {  # results folder -> label
    "sat": "Sat-LSTM",
    "meteo": "Meteo-LSTM",
    "fusion": "Fusion-LSTM",
    "gat1h": "GAT-LSTM (1 hop)",
    "gat2h": "GAT-LSTM (2 hops)",
    "gat3h": "GAT-LSTM (3 hops)",
}
TEST_MODELS = ["sat", "meteo", "fusion", "gat2h"]
COLORS = {
    "Sat-LSTM": "#E3A33B",
    "Meteo-LSTM": "#167D8D",
    "Fusion-LSTM": "#8C6BB1",
    "GAT-LSTM (1 hop)": "#F4A582",
    "GAT-LSTM (2 hops)": "#D05A36",
    "GAT-LSTM (3 hops)": "#7F1D1D",
}

SWOT_PRODUCTS = {  # file name -> (discharge column, label)
    "consensus": ("consensus_q", "SWOT consensus"),
    "sic4dvar": ("sic4dvar_q", "SWOT SIC4DVar"),
}
PRODUCT_COLORS = {"SWOT consensus": "#167D8D", "SWOT SIC4DVar": "#D05A36"}
MIN_DAYS = 10  # stations with fewer common days with a SWOT product are dropped

# Basemap style
WATER_BG, LAND_COLOR = "#d6ebf5", "#e6e6e6"
CITY_COLOR = "0.35"
MAJOR_CITIES = {  # name -> (lon, lat, label offset in points, horizontal alignment)
    "Montréal": (-73.57, 45.50, (6, -7), "left"),
    "Québec": (-71.21, 46.81, (6, 3), "left"),
    "Ottawa": (-75.70, 45.42, (-6, 5), "right"),
    "Toronto": (-79.38, 43.65, (-6, 4), "right"),
    "Halifax": (-63.57, 44.65, (6, 0), "left"),
    "Boston": (-71.06, 42.36, (6, 2), "left"),
    "Albany": (-73.76, 42.65, (-6, 0), "right"),
    "Detroit": (-83.05, 42.33, (-6, 2), "right"),
}


# ----------------------------------------------------------------------------- data


def read_basins(path: str | Path) -> list[str]:
    """Station identifiers listed in a basin file, one per line."""
    return Path(path).read_text().split()


def load_metrics(split: str, models: list[str] | None = None) -> dict[str, pd.DataFrame]:
    """Model label -> per-station metrics (indexed by station_id) of results/<split>/."""
    models = models or (list(MODELS) if split == "cv" else TEST_MODELS)
    return {
        MODELS[m]: pd.read_csv(RESULTS / split / m / "metrics_per_station.csv").set_index("station_id").sort_index()
        for m in models
    }


def load_summary(split: str, model: str) -> dict:
    """Content of results/<split>/<model>/summary.json."""
    return json.loads((RESULTS / split / model / "summary.json").read_text())


def load_predictions(split: str, model: str) -> pd.DataFrame:
    """Daily simulated discharge (date x station) of results/<split>/<model>/predictions.csv.gz."""
    df = pd.read_csv(RESULTS / split / model / "predictions.csv.gz", parse_dates=["date"])
    return df.pivot(index="date", columns="station_id", values="q_sim")


def load_observed(stations: list[str]) -> pd.DataFrame:
    """Daily observed discharge Q_cms (date x station) from data/time_series/."""
    return pd.DataFrame(
        {st: xr.open_dataset(DATA / "time_series" / f"{st}.nc")["Q_cms"].to_series() for st in stations}
    )


def load_swot(product: str) -> pd.Series:
    """Daily SWOT discharge indexed by (station, date); station-day duplicates averaged."""
    column, _ = SWOT_PRODUCTS[product]
    df = pd.read_csv(RESULTS / "swot_discharge_product" / f"{product}.csv")
    df["date"] = pd.to_datetime(df["date"])
    return df.groupby(["station_id", "date"])[column].mean()


# -------------------------------------------------------------------------- metrics


def nse(sim: np.ndarray, obs: np.ndarray) -> float:
    """Nash-Sutcliffe efficiency of a simulation against the observations."""
    return 1 - np.sum((sim - obs) ** 2) / np.sum((obs - obs.mean()) ** 2)


def kge(sim: np.ndarray, obs: np.ndarray) -> float:
    """Kling-Gupta efficiency of a simulation against the observations."""
    r = np.corrcoef(sim, obs)[0, 1]
    return 1 - np.sqrt((r - 1) ** 2 + (sim.std() / obs.std() - 1) ** 2 + (sim.mean() / obs.mean() - 1) ** 2)


def summarize(metrics: pd.DataFrame) -> dict[str, float]:
    """Mean/median NSE and KGE and share of NSE > 0 of a per-station metrics table."""
    return {
        "n stations": len(metrics),
        "mean NSE": metrics["nse"].mean(),
        "med NSE": metrics["nse"].median(),
        "mean KGE": metrics["kge"].mean(),
        "med KGE": metrics["kge"].median(),
        "% NSE > 0": 100 * (metrics["nse"] > 0).mean(),
    }


def swot_comparison(
    split: str, product: str, min_days: int = MIN_DAYS
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.DataFrame]]:
    """NSE and KGE of each model and of a SWOT product on their common days, per station.

    For each station, the common days are those with an observation, a SWOT discharge and a
    simulation of every model of the split.

    Args:
        split: ``cv`` or ``test``.
        product: SWOT product file name (key of ``SWOT_PRODUCTS``).
        min_days: Stations with fewer common days are dropped.

    Returns:
        ``(metrics, frames)``: ``metrics[name]`` is a station-indexed table with nse and kge
        (name = model label or product label), ``frames[station]`` the common-day series.
    """
    _, label = SWOT_PRODUCTS[product]
    models = list(MODELS) if split == "cv" else TEST_MODELS
    swot_q = load_swot(product)
    sims = {MODELS[m]: load_predictions(split, m) for m in models}
    stations = sorted(
        set.intersection(*(set(s.columns) for s in sims.values())) & set(swot_q.index.get_level_values(0))
    )
    observed = load_observed(stations)

    frames = {}
    for st in stations:
        frame = pd.DataFrame({"obs": observed[st], label: swot_q.loc[st]})
        for name, sim in sims.items():
            frame[name] = sim[st]
        frame = frame.dropna()
        if len(frame) >= min_days:
            frames[st] = frame

    metrics = {
        name: pd.DataFrame(
            {
                st: {
                    "nse": nse(f[name].to_numpy(), f["obs"].to_numpy()),
                    "kge": kge(f[name].to_numpy(), f["obs"].to_numpy()),
                }
                for st, f in frames.items()
            }
        ).T
        for name in [label, *sims]
    }
    return metrics, frames


# ------------------------------------------------------------------------- plotting


# PLR0913: each argument is an optional figure setting with a default.
def draw_boxes(  # noqa: PLR0913
    ax: Axes,
    values: dict[str, np.ndarray | pd.Series],
    lim: tuple[float, float],
    label: str,
    title: str,
    scale: str = "linear",
    ref: float | None = None,
    horizontal: bool = False,
    stat: str = "mean",
    show_out_of_range: bool = True,
    colors: dict[str, str] = COLORS,
) -> None:
    """Box plots in model colours, with optional counts for values outside the axis limits.

    Args:
        ax: Axes to draw on.
        values: Scores of each model, keyed by model label.
        lim: Axis limits of the scores.
        label: Axis label of the scores.
        title: Panel title.
        scale: ``linear`` or ``log`` (base 2).
        ref: Value of a dashed reference line, if any.
        horizontal: Draw horizontal boxes, first model on top.
        stat: Statistic written on each box: ``mean`` or ``median``.
        show_out_of_range: Add the number of values outside ``lim`` to the tick labels.
        colors: Box colour of each model label.
    """
    names = list(values)
    lo, hi = lim
    # Horizontal: first model on top
    pos = np.arange(len(names), 0, -1) if horizontal else np.arange(1, len(names) + 1)
    boxes = ax.boxplot(
        [values[n] for n in names],
        positions=pos,
        orientation="horizontal" if horizontal else "vertical",
        patch_artist=True,
        widths=0.6,
        medianprops={"color": "black", "linewidth": 1.5},
        flierprops={"marker": "o", "markerfacecolor": "none", "markersize": 4, "alpha": 0.6},
    )
    labels = []
    for p, patch, name in zip(pos, boxes["boxes"], names, strict=True):
        v = np.asarray(values[name], float)
        patch.set_facecolor(to_rgba(colors[name], 0.85))
        s = np.median(v) if stat == "median" else v.mean()
        x, y = (np.clip(s, lo, hi), p) if horizontal else (p, np.clip(s, lo, hi))
        ax.text(
            float(x),
            float(y),
            f"{s:.2f}",
            ha="center",
            va="center",
            fontsize=10,
            fontweight="bold",
            bbox={"boxstyle": "round", "facecolor": "white", "alpha": 0.85},
        )
        tick_label = name.replace(" (", "\n(")
        if show_out_of_range:
            n_lo, n_hi = int((v < lo).sum()), int((v > hi).sum())
            off = [t for t in [f"{n_lo} < {lo:g}" if n_lo else "", f"{n_hi} > {hi:g}" if n_hi else ""] if t]
            if off:
                sep = " " if horizontal else "\n"
                tick_label += f"{sep}[{', '.join(off)}]"
        labels.append(tick_label)

    val_axis = ax.xaxis if horizontal else ax.yaxis
    if ref is not None:
        (ax.axvline if horizontal else ax.axhline)(ref, color="black", ls="--", lw=1, zorder=0)
    (ax.set_yticks if horizontal else ax.set_xticks)(pos, labels, fontsize=9.5)
    set_lim = ax.set_xlim if horizontal else ax.set_ylim
    if scale == "log":
        (ax.set_xscale if horizontal else ax.set_yscale)("log", base=2)
        val_axis.set_major_locator(FixedLocator([0.25, 0.5, 1, 2, 4]))
        val_axis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
        val_axis.set_minor_locator(FixedLocator([]))
        set_lim(lo, hi)
    else:
        set_lim(lo, hi + 0.03)
    (ax.set_xlabel if horizontal else ax.set_ylabel)(label, fontsize=12, fontweight="bold")
    ax.grid(axis="x" if horizontal else "y", alpha=0.25)
    ax.set_title(title, loc="left", fontsize=12)


def load_basemap() -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Natural Earth countries and states/provinces (downloaded)."""

    def read(scale: str, name: str) -> gpd.GeoDataFrame:
        # urllib honours the system proxy and certificates, unlike GDAL's /vsicurl/.
        # S310: NE_URL is a constant HTTPS URL; only its path segments are formatted.
        with urllib.request.urlopen(NE_URL.format(scale, name)) as response:  # noqa: S310
            return gpd.read_file(io.BytesIO(response.read()))

    return (read("110m", "ne_110m_admin_0_countries"), read("50m", "ne_50m_admin_1_states_provinces"))


def draw_basemap(
    ax: Axes, countries: gpd.GeoDataFrame, provinces: gpd.GeoDataFrame, extent: tuple[float, float, float, float]
) -> None:
    """Draw land, state/province borders and major cities within ``extent`` (lon min, lon max, lat min, lat max)."""
    ax.set_facecolor(WATER_BG)
    countries.plot(ax=ax, facecolor=LAND_COLOR, edgecolor="none", zorder=0)
    provinces.boundary.plot(ax=ax, color="0.6", linewidth=0.4, zorder=1)
    halo = [pe.withStroke(linewidth=2, foreground="white")]
    for name, (lon, lat, offset, ha) in MAJOR_CITIES.items():
        ax.scatter(lon, lat, marker="s", s=18, color=CITY_COLOR, linewidths=0, zorder=3)
        ax.annotate(
            name,
            (lon, lat),
            xytext=offset,
            textcoords="offset points",
            ha=ha,
            va="center",
            fontsize=10,
            style="italic",
            color=CITY_COLOR,
            path_effects=halo,
            zorder=3,
        )
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude", fontsize=13)
    ax.set_ylabel("Latitude", fontsize=13)
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.3, linewidth=0.5)


def save(fig: Figure, name: str) -> None:
    """Save a figure to analysis/figures/ at 200 dpi."""
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, dpi=200, bbox_inches="tight")


def pair_scores(sim: pd.Series, obs: pd.Series) -> dict[str, float] | None:
    """NSE and KGE of a simulation on the days it shares with the observations.

    Args:
        sim: Simulated discharge indexed by date.
        obs: Observed discharge indexed by date.

    Returns:
        The NSE, KGE and number of common days, or None with fewer than two common days.
    """
    frame = pd.concat([sim.rename("s"), obs.rename("o")], axis=1, sort=True).dropna()
    if len(frame) < 2:
        return None
    s, o = frame["s"].to_numpy(), frame["o"].to_numpy()
    return {"nse": nse(s, o), "kge": kge(s, o), "n": len(frame)}


def nse_color(value: float, classes: list[tuple[float, str, str]]) -> str:
    """Colour of the first NSE class whose lower bound lies below ``value``.

    Args:
        value: NSE of a station.
        classes: (lower bound, colour, label) tuples, sorted by decreasing lower bound.

    Returns:
        The colour of the matching class.
    """
    return next(color for lower, color, _ in classes if value > lower)


def paired_greater(a: np.ndarray | pd.Series, b: np.ndarray | pd.Series) -> dict[str, float | str]:
    """Paired comparison of two models station by station, with H1: a > b.

    Args:
        a: Scores of model A, one per station.
        b: Scores of model B at the same stations.

    Returns:
        Medians, differences, one-sided Wilcoxon statistic and p-value, paired Cohen's d and
        matched-pairs rank-biserial correlation.
    """
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    nz = d[d != 0]
    ranks = rankdata(np.abs(nz))
    w_plus, w_minus = ranks[nz > 0].sum(), ranks[nz < 0].sum()
    stat, p = wilcoxon(a, b, alternative="greater")
    return {
        "n": len(d),
        "med A": np.median(a),
        "med B": np.median(b),
        "mean diff": d.mean(),
        "med diff": np.median(d),
        "A > B": f"{int((d > 0).sum())}/{len(d)}",
        "W": stat,
        "p": p,
        "cohen_d": d.mean() / d.std(ddof=1),
        "r_rb": (w_plus - w_minus) / (w_plus + w_minus),
    }


def centre_of_volume(q: np.ndarray) -> int:
    """Day index at which half of the window's volume has passed."""
    return int(np.searchsorted(np.cumsum(q) / q.sum(), 0.5))


def freshet_errors(sim: np.ndarray, obs: np.ndarray) -> dict[str, float]:
    """Timing, peak and volume errors of a simulated freshet.

    Args:
        sim: Simulated daily discharge over the freshet window.
        obs: Observed daily discharge over the same days.

    Returns:
        Peak and centre-of-volume timing errors (days), peak magnitude and volume errors (%).
    """
    return {
        "peak_timing": int(np.argmax(sim)) - int(np.argmax(obs)),
        "cov_timing": centre_of_volume(sim) - centre_of_volume(obs),
        "peak_magnitude": 100 * (sim.max() - obs.max()) / obs.max(),
        "volume": 100 * (sim.sum() - obs.sum()) / obs.sum(),
    }


def best_lag(frame: pd.DataFrame, label: str, max_lag: int) -> int:
    """Shift (days, > 0 = simulation late) maximising the correlation with the observations.

    Args:
        frame: Daily ``obs`` column and one column per model.
        label: Column of the model to shift.
        max_lag: Largest shift tested in each direction (days).

    Returns:
        The lag with the highest correlation.
    """
    r = pd.Series({lag: frame["obs"].corr(frame[label].shift(-lag)) for lag in range(-max_lag, max_lag + 1)})
    return int(r.idxmax())


def describe_groups(field: pd.DataFrame, by: str, order: list) -> pd.DataFrame:
    """Median NSE gain per group and one-sided Wilcoxon p-value of a positive gain.

    Args:
        field: One row per station with a ``dnse`` column and the grouping column.
        by: Grouping column.
        order: Group values, in display order.

    Returns:
        One row per group with its size, median gain and p-value.
    """
    rows = []
    for name in order:
        g = field.loc[field[by] == name, "dnse"]
        rows.append(
            {
                by: name,
                "n": len(g),
                "median ΔNSE": g.median(),
                "p ΔNSE > 0": wilcoxon(g, alternative="greater").pvalue,
            }
        )
    return pd.DataFrame(rows).set_index(by)


RIVER_COLOR = "#6BAED6"
FLOW_COLOR = "#08519C"
OTHER_REACH = "0.8"


def meander(y: np.ndarray | float, x0: float = 0.0, amplitude: float = 0.12) -> np.ndarray | float:
    """X position of the sketched main stem at height ``y``."""
    return x0 + amplitude * np.sin(2.6 * y)


def tributary(side: int, y: np.ndarray | float) -> np.ndarray | float:
    """Tributary from the top corner (side = ±1) joining the main stem at y = 1.4."""
    t = (y - 1.4) / (2.6 - 1.4)
    return meander(1.4) + side * 0.85 * t**0.8


def flow_arrow(ax: Axes, path: Callable[[float], float | np.ndarray], y: float, dy: float = 0.13) -> None:
    """Draw a flow-direction arrow along ``path`` around height ``y``."""
    ax.annotate(
        "",
        xy=(path(y - dy), y - dy),
        xytext=(path(y + dy), y + dy),
        zorder=2,
        arrowprops={"arrowstyle": "-|>", "color": FLOW_COLOR, "lw": 1.6, "mutation_scale": 13},
    )


def draw_river(ax: Axes, y_top: float, branches: list[int]) -> None:
    """Draw the main stem up to ``y_top`` and one tributary per side in ``branches``."""
    y = np.linspace(-0.6, y_top, 200)
    ax.plot(meander(y), y, color=RIVER_COLOR, lw=6, solid_capstyle="round", zorder=1)
    for side in branches:
        yt = np.linspace(1.4, 2.6, 100)
        ax.plot(tributary(side, yt), yt, color=RIVER_COLOR, lw=4.5, solid_capstyle="round", zorder=1)
        flow_arrow(ax, partial(tributary, side), 1.75, dy=0.1)
    for y_arrow in (0.5, 1.5, -0.45):
        if y_arrow < y_top - 0.2:
            flow_arrow(ax, meander, y_arrow)


def draw_reach(ax: Axes, x: float | np.ndarray, y: float, kind: str, color: str) -> None:
    """Draw a reach marker: ``gauged``, ``upstream`` or ``other``."""
    face = {"gauged": color, "upstream": "white", "other": OTHER_REACH}[kind]
    ax.scatter(
        x,
        y,
        s=150 if kind == "gauged" else 110,
        color=face,
        edgecolors="0.15",
        linewidths=1.3,
        zorder=3,
    )


def draw_schematic(ax: Axes, group: str, color: str) -> None:
    """Sketch the two-hop upstream neighbourhood of a ``headwater``, ``single channel`` or ``confluence`` reach."""
    if group == "confluence":
        draw_river(ax, 1.4, [-1, 1])
        draw_reach(ax, meander(1), 1, "upstream", color)
        for side in (-1, 1):
            draw_reach(ax, tributary(side, 2.1), 2.1, "upstream", color)
        draw_reach(ax, meander(0), 0, "gauged", color)
    elif group == "single channel":
        draw_river(ax, 2.6, [])
        for y in (1, 2):
            draw_reach(ax, meander(y), y, "upstream", color)
        draw_reach(ax, meander(0), 0, "gauged", color)
    else:  # same river; the gauged reach is the first one below the source
        draw_river(ax, 2.35, [])
        ax.text(
            float(meander(2.35)) + 0.2,
            2.35,
            "source",
            fontsize=9,
            color="0.4",
            va="center",
            style="italic",
        )
        draw_reach(ax, meander(2), 2, "gauged", color)
        for y in (0, 1):
            draw_reach(ax, meander(y), y, "other", color)
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-0.9, 2.8)
    ax.set_aspect("equal")
    ax.axis("off")
