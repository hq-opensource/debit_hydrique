#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hydro-Québec
"""Gap-fill the SWOT variables of a NeuralHydrology dataset (first pipeline step).

For each variable of SWOT_VARS_TO_FFILL and each reach:
  * no observation at all: filled with 0;
  * before the first observation: filled with the mean of the reach;
  * afterwards: forward-filled with the last observation.
reach_q is set to 4 (no observation) before the first SWOT overpass, then carries
the last observed quality flag. swot_avail is left unchanged, so the observation
days remain identifiable by the next steps (dynamic_swot_filter.py, kalman.py).

The input dataset is never modified. The output must contain no NaN in the static
attributes nor in the dynamic inputs (the discharge targets may contain NaN).

Usage (from the repository root):
    python preprocessing/ffill_dataset.py --input data --output data_ffill
"""

from __future__ import annotations

import argparse
import logging
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr

logger = logging.getLogger(__name__)


class InputNotFoundError(FileNotFoundError):
    """The input dataset does not exist."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"Input dataset not found: {path}")


class OutputExistsError(FileExistsError):
    """The output folder exists and --overwrite was not given."""

    def __init__(self, path: Path) -> None:
        super().__init__(f"Output already exists: {path}. Use --overwrite to replace it.")


class MissingValuesError(ValueError):
    """The gap-filled dataset still contains NaN in its inputs."""

    def __init__(self, count: int, where: str, examples: list[str] | None = None) -> None:
        detail = f", e.g. {', '.join(examples)}" if examples else ""
        super().__init__(f"{count} NaN in the {where}{detail}")


SWOT_VARS_TO_FFILL = [
    "wse",
    "slope",
    "width",
    "wse_u",
    "slope_u",
    "width_u",
    "ice_clim_clean",
    "dark_frac",
    "xtrk_dist",
]
TARGETS = ("Q_cms", "Q_log")
REACH_Q_NO_OBS = 4.0


def forward_fill(raw: np.ndarray) -> np.ndarray:
    """Gap-fill one SWOT series: reach mean before the first observation, last observation afterwards.

    Args:
        raw: Daily series with NaN on days without an observation.

    Returns:
        The filled float32 series, or zeros if the reach has no observation.
    """
    out = raw.astype(np.float32).copy()
    has_obs = ~np.isnan(raw)
    obs_indices = np.where(has_obs)[0]
    if len(obs_indices) == 0:
        return np.zeros_like(out, dtype=np.float32)

    first_obs_idx = int(obs_indices[0])
    mean_val = float(np.nanmean(raw))
    out[:first_obs_idx] = mean_val
    last_val = mean_val
    for i in range(first_obs_idx, len(out)):
        if has_obs[i]:
            last_val = out[i]
        else:
            out[i] = last_val
    return out


def forward_fill_reach_q(reach_q_raw: np.ndarray, obs_mask: np.ndarray | None) -> np.ndarray:
    """Carry the last observed quality flag forward; ``REACH_Q_NO_OBS`` before the first observation.

    Args:
        reach_q_raw: Daily ``reach_q`` with NaN on days without an observation.
        obs_mask: Observation days; defaults to the non-NaN days of ``reach_q_raw``.

    Returns:
        The filled float32 quality flags.
    """
    out = np.full(reach_q_raw.shape, REACH_Q_NO_OBS, dtype=np.float32)
    if obs_mask is None:
        obs_mask = ~np.isnan(reach_q_raw)
    obs_indices = np.where(obs_mask)[0]
    if len(obs_indices) == 0:
        return out

    last_quality = REACH_Q_NO_OBS
    for i in range(int(obs_indices[0]), len(reach_q_raw)):
        if obs_mask[i] and not np.isnan(reach_q_raw[i]):
            last_quality = float(reach_q_raw[i])
        out[i] = last_quality
    return out


def copy_dataset(input_dir: Path, output_dir: Path, overwrite: bool) -> None:
    """Copy the input dataset to ``output_dir``, replacing it only with ``overwrite``."""
    if not input_dir.exists():
        raise InputNotFoundError(input_dir)
    if output_dir.exists():
        if not overwrite:
            raise OutputExistsError(output_dir)
        logger.info("Removing existing output: %s", output_dir)
        shutil.rmtree(output_dir)
    shutil.copytree(input_dir, output_dir)


def apply_ffill(output_dir: Path) -> int:
    """Gap-fill the SWOT variables of every station file of ``output_dir`` in place.

    Returns:
        The number of station files processed.
    """
    nc_files = sorted((output_dir / "time_series").glob("*.nc"))
    logger.info("%d NetCDF files to process", len(nc_files))
    for nc_path in nc_files:
        with xr.open_dataset(nc_path) as ds_in:
            ds = ds_in.load()
        for var in SWOT_VARS_TO_FFILL:
            if var in ds:
                ds[var] = (ds[var].dims, forward_fill(ds[var].values), ds[var].attrs)
        if "reach_q" in ds:
            obs_mask = ds["swot_avail"].values > 0 if "swot_avail" in ds else None
            ds["reach_q"] = (
                ds["reach_q"].dims,
                forward_fill_reach_q(ds["reach_q"].values, obs_mask),
                ds["reach_q"].attrs,
            )
        tmp_path = nc_path.with_suffix(".tmp.nc")
        ds.to_netcdf(tmp_path)
        tmp_path.replace(nc_path)
    return len(nc_files)


def assert_no_nan(output_dir: Path) -> None:
    """Check that the static attributes and dynamic inputs contain no NaN.

    Raises:
        MissingValuesError: If any NaN remains.
    """
    static_df = pd.read_csv(output_dir / "attributes" / "static_attributes.csv")
    n_static = int(static_df.select_dtypes("number").isna().sum().sum())
    if n_static:
        raise MissingValuesError(n_static, "static attributes")

    issues = []
    for nc_path in sorted((output_dir / "time_series").glob("*.nc")):
        with xr.open_dataset(nc_path) as ds:
            for var in ds.data_vars:
                values = ds[var].values
                floating = np.issubdtype(values.dtype, np.floating)
                if var not in TARGETS and floating and np.isnan(values).any():
                    issues.append(f"{nc_path.name}:{var}")
    if issues:
        raise MissingValuesError(len(issues), "dynamic inputs", issues[:20])
    logger.info("No NaN in the static attributes and dynamic inputs")


def main() -> None:
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True, help="Source dataset (not modified).")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--overwrite", action="store_true", help="Replace the output if it exists.")
    args = p.parse_args()
    copy_dataset(args.input, args.output, args.overwrite)
    n = apply_ffill(args.output)
    logger.info("Done: %d files gap-filled -> %s", n, args.output)
    assert_no_nan(args.output)


if __name__ == "__main__":
    main()
