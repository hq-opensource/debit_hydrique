#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hydro-Québec
"""Quality-aware outlier filter for raw SWOT reach observations (wse, width, slope).

Each variable is filtered independently. An observation x_t with quality flag q_t
(``reach_q``) is compared with up to ``n_neighbors`` temporal neighbours (half
before, half after, excluding x_t) and rejected when

    |x_t - median(neighbours)| > k(q_t) * std(neighbours)

with k = inf for good (q=0, never rejected), 5 for suspect (q=1), 2 for degraded
(q=2) and 1 for bad (q=3). Observations without a quality flag are never
rejected nor used as neighbours. Rejected values are set to NaN; nothing is
interpolated or filled. If every observation of a reach is flagged bad, all its
wse, width and slope observations are removed. ``swot_avail`` and the other
variables are left unchanged.

Input/output: NeuralHydrology layout (time_series/<id>.nc, attributes/, basins.txt)
with SWOT variables NaN on days without an overpass (``swot_avail`` == 0).
A filtering_report.json with removal counts is written to --output.

Usage (from the repository root):
    python preprocessing/dynamic_swot_filter.py --input data --output data_filtered
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
from pathlib import Path

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)

SWOT_VARIABLES = ("wse", "width", "slope")
QUALITY_NAMES = {0: "good", 1: "suspect", 2: "degraded", 3: "bad"}


def is_outlier(idx: int, values: np.ndarray, quality: np.ndarray, n_neighbors: int, k: float) -> bool:
    """Whether observation ``idx`` deviates from its temporal neighbours by more than ``k`` standard deviations.

    Args:
        idx: Index of the observation.
        values: Daily series of the variable.
        quality: Daily quality flag; only flagged observations serve as neighbours.
        n_neighbors: Number of neighbours, half before and half after ``idx``.
        k: Threshold in standard deviations; infinite means never rejected.

    Returns:
        True if the observation is an outlier.
    """
    if not np.isfinite(k):
        return False
    half = n_neighbors // 2
    cand = np.flatnonzero(np.isfinite(values) & np.isin(quality, list(QUALITY_NAMES)))
    cand = cand[cand != idx]
    neigh = np.concatenate([cand[cand < idx][-half:], cand[cand > idx][:half]])
    if neigh.size < 2:
        return False
    std = np.std(values[neigh], ddof=1)
    return std > 0 and abs(values[idx] - np.median(values[neigh])) > k * std


def filter_reach(
    quality: np.ndarray,
    values: dict[str, np.ndarray],
    n_neighbors: int,
    thresholds: dict[int, float],
) -> dict[str, np.ndarray]:
    """Rejection mask per variable on observation days only."""
    if np.all(quality == 3):
        return {v: np.isfinite(values[v]) for v in SWOT_VARIABLES}
    reject = {}
    for v in SWOT_VARIABLES:
        reject[v] = np.array(
            [
                np.isfinite(values[v][i])
                and quality[i] in thresholds
                and is_outlier(i, values[v], quality, n_neighbors, thresholds[int(quality[i])])
                for i in range(quality.size)
            ],
            dtype=bool,
        )
    return reject


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--n-neighbors", type=int, default=4)
    p.add_argument("--suspect-std-threshold", type=float, default=5.0)
    p.add_argument("--degraded-std-threshold", type=float, default=2.0)
    p.add_argument("--bad-std-threshold", type=float, default=1.0)
    args = p.parse_args()
    thresholds = {
        0: np.inf,
        1: args.suspect_std_threshold,
        2: args.degraded_std_threshold,
        3: args.bad_std_threshold,
    }

    out_ts = args.output / "time_series"
    out_ts.mkdir(parents=True, exist_ok=True)
    for item in ("attributes", "splits", "basins.txt"):
        src, dst = args.input / item, args.output / item
        if src.exists() and not dst.exists():
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)

    files = sorted((args.input / "time_series").glob("*.nc"))
    totals = {v: {"n_obs": 0, **{f"removed_{n}": 0 for n in QUALITY_NAMES.values()}} for v in SWOT_VARIABLES}
    per_reach, all_bad = [], []
    for f in files:
        with xr.open_dataset(f) as src:
            ds = src.load()
        obs = ds["swot_avail"].fillna(0).values.astype(bool)
        row = {"basin_id": f.stem, "n_obs": int(obs.sum())}
        if obs.any():
            quality = ds["reach_q"].values[obs].astype(float)
            values = {v: ds[v].values[obs].astype(float) for v in SWOT_VARIABLES}
            if np.all(quality == 3):
                all_bad.append(f.stem)
            reject = filter_reach(quality, values, args.n_neighbors, thresholds)
            for v in SWOT_VARIABLES:
                arr = ds[v].values.copy()
                idx = np.flatnonzero(obs)[reject[v]]
                arr[idx] = np.nan
                ds[v] = (ds[v].dims, arr, ds[v].attrs)
                row[f"removed_{v}"] = int(reject[v].sum())
                totals[v]["n_obs"] += int(np.isfinite(values[v]).sum())
                for q, name in QUALITY_NAMES.items():
                    totals[v][f"removed_{name}"] += int((reject[v] & (quality == q)).sum())
        ds.attrs["swot_filter"] = (
            "quality-aware outlier filter, rejected observations "
            f"set to NaN; n_neighbors={args.n_neighbors}, "
            f"thresholds={thresholds}"
        )
        ds.to_netcdf(out_ts / f.name)
        per_reach.append(row)

    report = {
        "parameters": {
            "n_neighbors": args.n_neighbors,
            "std_thresholds": {QUALITY_NAMES[q]: (None if np.isinf(k) else k) for q, k in thresholds.items()},
        },
        "n_reaches": len(files),
        "all_bad_reaches": all_bad,
        "per_variable": totals,
        "per_reach": per_reach,
    }
    (args.output / "filtering_report.json").write_text(json.dumps(report, indent=2))
    for v, t in totals.items():
        removed = sum(t[f"removed_{n}"] for n in QUALITY_NAMES.values())
        logger.info(
            f"{v:>6}: {removed}/{t['n_obs']} observations removed ({100 * removed / max(t['n_obs'], 1):.1f} %)"
        )
    logger.info(f"-> {args.output}")


if __name__ == "__main__":
    main()
