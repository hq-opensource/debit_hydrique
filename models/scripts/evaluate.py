# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hydro-Québec
r"""Per-station metrics of daily discharge predictions against the observations in data/.

Input: a CSV (optionally .gz) with columns date, station_id, q_sim (and optionally fold).
Output in --output: metrics_per_station.csv (nse, kge, rmse, r, alpha, beta, nnse) and
summary.json (mean / median over stations, share of stations with NSE > 0 and > 0.5).

Usage:
    python models/scripts/evaluate.py \\
        --predictions runs/gat2h_fold0/predictions.csv.gz --output runs/gat2h_fold0
"""

import argparse
import json
import logging
import re
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger(__name__)


class InvalidStationIdError(ValueError):
    """A station_id would not map to a file name of data/time_series."""

    def __init__(self, station: object) -> None:
        super().__init__(f"invalid station_id: {station!r}")


def nse(obs: np.ndarray, sim: np.ndarray) -> float:
    """Nash-Sutcliffe efficiency; NaN when the observations are constant."""
    denom = np.sum((obs - obs.mean()) ** 2)
    return float(1.0 - np.sum((obs - sim) ** 2) / denom) if denom > 0 else np.nan


def kge(obs: np.ndarray, sim: np.ndarray) -> tuple[float, float, float, float]:
    """(KGE, r, alpha, beta), Gupta et al. (2009)."""
    if obs.std() == 0 or sim.std() == 0 or obs.mean() == 0:
        return np.nan, np.nan, np.nan, np.nan
    r = float(np.corrcoef(obs, sim)[0, 1])
    alpha = float(sim.std() / obs.std())
    beta = float(sim.mean() / obs.mean())
    return float(1.0 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)), r, alpha, beta


def station_metrics(obs: np.ndarray, sim: np.ndarray) -> dict | None:
    """NSE, KGE and its components, RMSE and NNSE on the days both series are finite.

    Returns:
        The metrics and the number of days, or None with fewer than two common days.
    """
    m = np.isfinite(obs) & np.isfinite(sim)
    if m.sum() < 2:
        return None
    o, s = np.asarray(obs, float)[m], np.asarray(sim, float)[m]
    n = nse(o, s)
    k, r, alpha, beta = kge(o, s)
    return {
        "nse": n,
        "kge": k,
        "rmse": float(np.sqrt(np.mean((o - s) ** 2))),
        "r": r,
        "alpha": alpha,
        "beta": beta,
        "nnse": 1.0 / (2.0 - n),
        "n_days": int(m.sum()),
    }


def summarise(metrics: pd.DataFrame) -> dict[str, float]:
    """Mean and median of each metric over stations and share of stations with NSE > 0 and > 0.5."""
    out: dict[str, float] = {"n_stations": len(metrics)}
    for c in ("nse", "kge", "nnse", "r", "alpha", "beta"):
        out[f"mean_{c}"] = round(float(metrics[c].mean()), 4)
        out[f"median_{c}"] = round(float(metrics[c].median()), 4)
    out["pct_nse_gt_0"] = round(100 * float((metrics.nse > 0).mean()), 1)
    out["pct_nse_gt_0.5"] = round(100 * float((metrics.nse > 0.5).mean()), 1)
    return out


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--predictions", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--start-date", default=None, help="Ignore days before this date (YYYY-MM-DD).")
    args = p.parse_args()

    pred = pd.read_csv(args.predictions, parse_dates=["date"])
    if args.start_date:
        pred = pred[pred.date >= args.start_date]
    rows = []
    for station, g in pred.groupby("station_id"):
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", str(station)):
            raise InvalidStationIdError(station)
        with xr.open_dataset(args.data_dir / "time_series" / f"{station}.nc") as ds:
            obs = ds["Q_cms"].to_series()
        m = station_metrics(obs.reindex(g.date).to_numpy(), g.q_sim.to_numpy())
        if m is not None:
            fold = {"fold": int(g.fold.iloc[0])} if "fold" in g else {}
            rows.append({**fold, "station_id": station, **m})
    metrics = pd.DataFrame(rows)
    args.output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(args.output / "metrics_per_station.csv", index=False)
    summary = summarise(metrics)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    logger.info(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
