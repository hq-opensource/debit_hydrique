#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hydro-Québec
r"""Final NeuralHydrology dataset (last pipeline step), from the output of kalman.py.

Adds to every station:
  * days_since_swot: days since the last SWOT overpass (from swot_avail), clipped at 30;
  * Q_log = log(1 + Q_cms), the target of the models (Q_cms is kept).
All variables are written as float32. The attributes and the cross-validation
splits are copied unchanged.

Usage (from the repository root):
    python preprocessing/build_nh_dataset.py --input data_kalman --splits data/splits \\
        --output data_nh
"""

from __future__ import annotations

import argparse
import logging
import shutil
from collections.abc import Hashable
from pathlib import Path

import numpy as np
import xarray as xr

logger = logging.getLogger(__name__)

DAYS_SINCE_SWOT_CLIP = 30.0


def days_since_swot(avail: np.ndarray) -> np.ndarray:
    """Days since the last SWOT overpass (``avail`` > 0), clipped at ``DAYS_SINCE_SWOT_CLIP``."""
    out = np.full(avail.size, DAYS_SINCE_SWOT_CLIP, dtype=np.float32)
    last = None
    for i, a in enumerate(avail > 0):
        if a:
            out[i], last = 0.0, i
        elif last is not None:
            out[i] = min(float(i - last), DAYS_SINCE_SWOT_CLIP)
    return out


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="Output directory of kalman.py.")
    p.add_argument("--splits", type=Path, required=True, help="Cross-validation splits directory.")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()

    out_ts = args.output / "time_series"
    out_ts.mkdir(parents=True, exist_ok=True)
    for src, dst in (
        (args.input / "attributes", args.output / "attributes"),
        (args.input / "basins.txt", args.output / "basins.txt"),
        (args.splits, args.output / "splits"),
    ):
        if not dst.exists():
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)

    files = sorted((args.input / "time_series").glob("*.nc"))
    nan_inputs: dict[Hashable, list[str]] = {}
    for f in files:
        with xr.open_dataset(f) as src:
            ds = src.load()
        ds["days_since_swot"] = ("date", days_since_swot(ds["swot_avail"].values))
        ds["Q_log"] = ("date", np.log1p(np.clip(ds["Q_cms"].values, 0.0, None)))
        ds = ds.astype("float32")
        for v in ds.data_vars:
            if v not in ("Q_cms", "Q_log") and ds[v].isnull().any():
                nan_inputs.setdefault(v, []).append(f.stem)
        ds.to_netcdf(out_ts / f.name)

    for v, basins in nan_inputs.items():
        logger.warning(f"NaN in {v} at {len(basins)} stations (e.g. {basins[:3]})")
    logger.info(f"{len(files)} stations -> {args.output}")


if __name__ == "__main__":
    main()
