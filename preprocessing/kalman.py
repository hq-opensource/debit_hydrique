#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
# Copyright (c) 2026 Hydro-Québec
r"""Causal daily reconstruction of sparse SWOT series (wse, width, slope) with a Kalman filter.

The filter is a
local linear trend Kalman filter (statsmodels UnobservedComponents), whose
variances are estimated by maximum likelihood on the filter innovations.
No target variable (discharge) is read.

Model: one independent filter per variable (wse, width, slope), each with its own
variances; with --scope pooled (default) these variances are shared by all reaches
and the filter of each variable is applied to the daily series of every reach:
    level_{t+1} = level_t + trend_t + eta_t,   eta_t  ~ N(0, sigma2.level)
    trend_{t+1} = trend_t + zeta_t,            zeta_t ~ N(0, sigma2.trend)
    y_t         = level_t + eps_t,             eps_t  ~ N(0, sigma2.irregular)
Days without an observation (swot_avail == 0) are passed to statsmodels as NaN:
the filter only runs the prediction step there, and the likelihood only covers
observed days. Exact diffuse initialisation (use_exact_diffuse=True).

Estimation (deterministic, reproducible):
  * each series is standardised by the median and the median absolute deviation
    (x 1.4826) of its calibration observations; variances are estimated in these
    units and converted back to physical units;
  * -log L is minimised over log-variances (L-BFGS-B, bounded, 8 fixed starts,
    best kept); only observations between --cal-start and --cal-end are used;
  * --scope pooled: variances shared by all reaches (sum of log-likelihoods,
    evaluated in parallel over --workers processes);
    --scope reach: per-reach variances if the reach has at least --min-obs
    calibration observations, pooled variances otherwise;
  * the filter is then run over the whole period with these fixed variances;
    the output is the filtered (causal) state, never the smoothed state.

Outputs (--output): dataset in the --input layout where wse, width and slope are
replaced by the filtered level, plus <var>_kf_sd (posterior std of the level);
params.csv and run_metadata.json (arguments, versions, pooled variances). Before
the first observation of a reach, input values are kept and <var>_kf_sd is NaN.

Usage (from the repository root):
    python preprocessing/kalman.py --input data_filtered --raw data \\
        --output data_kalman --h-mode global --workers 32
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import shutil
import warnings
from collections.abc import Callable
from multiprocessing import Pool
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import scipy
import statsmodels
import xarray as xr
from scipy.optimize import OptimizeResult, minimize
from statsmodels.tsa.statespace.structural import UnobservedComponents

logger = logging.getLogger(__name__)


class OptimizationError(RuntimeError):
    """No start of the variance optimization reached a finite likelihood."""

    def __init__(self) -> None:
        super().__init__("no finite log-likelihood from any start")


H_EXP = 5.0 / 3.0
S_EXP = 0.5


def physics(wse: np.ndarray, width: np.ndarray, slope: np.ndarray, h_mode: str) -> tuple[np.ndarray, np.ndarray]:
    """h_approx (wse above the reach minimum) and a Manning-type proxy."""
    ref = np.fmin.accumulate(wse) if h_mode == "cummin" else np.nanmin(wse)
    h = np.clip(wse - ref, 0.0, None)
    mp = width * np.power(h, H_EXP) * np.power(np.clip(slope, 0.0, None), S_EXP)
    return h, mp


VARIABLES = ("wse", "width", "slope")
OBS_FLAG = "swot_avail"
NAMES = ("sigma2.irregular", "sigma2.level", "sigma2.trend")
LOG_BOUNDS = (-30.0, 5.0)  # log-variances, standardised units
STARTS = [(lr, ll, lt) for lr in (-3.0, -0.5) for ll in (-6.0, -2.0) for lt in (-14.0, -8.0)]
MIN_SCALE_OBS = 5
BIG = 1e12

warnings.filterwarnings("ignore", module="statsmodels")


# --------------------------------------------------------------------------- model
def build(z: np.ndarray) -> UnobservedComponents:
    """Local linear trend state-space model of a standardised series."""
    return UnobservedComponents(z, level="local linear trend", use_exact_diffuse=True)


def to_params(model: UnobservedComponents, theta: np.ndarray) -> np.ndarray:
    """Model parameters (variances) from log-variances ordered as ``NAMES``."""
    v = dict(zip(NAMES, np.exp(theta), strict=True))
    return np.array([v[n] for n in model.param_names])


def nll(model: UnobservedComponents, theta: np.ndarray) -> float:
    """Negative log-likelihood of the model for log-variances ``theta``; ``BIG`` if not finite."""
    ll = model.loglike(to_params(model, theta))
    return -ll if np.isfinite(ll) else BIG


def fit_model(objective: Callable[[np.ndarray], float]) -> tuple[np.ndarray, float, bool]:
    """Minimise ``objective`` over the log-variances from every start in ``STARTS``.

    Returns:
        The best log-variances, their log-likelihood and the convergence flag of the optimiser.
    """
    best: OptimizeResult | None = None
    for x0 in STARTS:
        res = minimize(objective, np.asarray(x0), method="L-BFGS-B", bounds=[LOG_BOUNDS] * 3)
        if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
            best = res
    if best is None:
        raise OptimizationError
    return best.x, -float(best.fun), bool(best.success)


def daily_filter(z: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Filtered (causal) level and its std on the full daily grid."""
    n = z.size
    level, sd = np.full(n, np.nan), np.full(n, np.nan)
    obs = np.flatnonzero(np.isfinite(z))
    if obs.size == 0:
        return level, sd
    t0 = obs[0]
    model = build(z[t0:])
    res = model.filter(to_params(model, theta))
    level[t0:] = res.filtered_state[0]
    sd[t0:] = np.sqrt(np.clip(res.filtered_state_cov[0, 0], 0.0, None))
    return level, sd


# --------------------------------------------------------------------------- parallelism
_MODELS: list[UnobservedComponents] = []


def _init_pool(series: list[np.ndarray]) -> None:
    global _MODELS
    _MODELS = [build(z) for z in series]


def _chunk_nll(job: tuple[np.ndarray, list[int]]) -> float:
    theta, idx = job
    return sum(nll(_MODELS[i], theta) for i in idx)


def fit_reach(
    job: tuple[str, str, np.ndarray],
) -> tuple[str, str, tuple[np.ndarray, float, bool]]:
    """Fit the variances of one reach and variable; ``job`` is (reach name, variable, calibration series)."""
    name, var, z_cal = job
    model = build(z_cal)
    theta, ll, ok = fit_model(lambda th: nll(model, th))
    return name, var, (theta, ll, ok)


# --------------------------------------------------------------------------- data
def read_reach(
    path: Path, bad_q: float | None, raw_dir: Path | None
) -> tuple[pd.DatetimeIndex, dict[str, np.ndarray]]:
    """Read the observed SWOT values of one reach, NaN on days without a valid observation.

    Args:
        path: Station NetCDF file.
        bad_q: Quality flag value to ignore, if any.
        raw_dir: Unfiltered dataset; values that differ from it were replaced by the filter and are ignored.

    Returns:
        The dates and the series of each variable of ``VARIABLES``.
    """
    with xr.open_dataset(path) as ds:
        dates = pd.DatetimeIndex(ds["date"].values)
        ok = ds[OBS_FLAG].fillna(0).values.astype(bool)
        if bad_q is not None and "reach_q" in ds:
            ok &= ds["reach_q"].values != bad_q
        vals = {v: ds[v].values.astype(float) for v in VARIABLES}
    y = {}
    for v in VARIABLES:
        keep = ok & np.isfinite(vals[v])
        if raw_dir is not None:
            # the filtered dataset replaces rejected obs by interpolation (swot_avail stays 1)
            with xr.open_dataset(raw_dir / "time_series" / path.name) as raw:
                keep &= np.isclose(vals[v], raw[v].reindex(date=dates).values.astype(float), rtol=1e-5, atol=0)
        y[v] = np.where(keep, vals[v], np.nan)
    return dates, y


def standardise(y: np.ndarray, cal: np.ndarray) -> tuple[float, float, str] | None:
    """Robust centre/scale of the calibration observations (else of the first observations)."""
    obs_cal, source = y[cal & np.isfinite(y)], "calibration"
    if obs_cal.size < MIN_SCALE_OBS:
        obs_cal, source = y[np.isfinite(y)][:10], "first_obs"
    if obs_cal.size < 2:
        return None
    c = float(np.median(obs_cal))
    s = float(1.4826 * np.median(np.abs(obs_cal - c)))
    if not s > 0:
        s = float(np.std(obs_cal))
    return (c, s, source) if s > 0 else None


def calibration_series(y: np.ndarray, cal: np.ndarray, c: float, s: float) -> np.ndarray:
    """Standardised calibration-period series, from its first observation."""
    z = np.where(cal, (y - c) / s, np.nan)[cal]
    obs = np.flatnonzero(np.isfinite(z))
    return z[obs[0] :] if obs.size else z[:0]


# --------------------------------------------------------------------------- main
# C901/PLR0912/PLR0915: sequential preprocessing step kept as published.
def main() -> None:  # noqa: C901, PLR0912, PLR0915
    """Command-line entry point."""
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--basins",
        type=Path,
        default=None,
        help="File listing the reaches to process (default: all of --input).",
    )
    p.add_argument("--cal-start", default="2023-06-01")
    p.add_argument(
        "--cal-end",
        default="2024-03-25",
        help="Last day whose observations are used for estimation.",
    )
    p.add_argument("--scope", choices=("pooled", "reach"), default="pooled")
    p.add_argument(
        "--min-obs",
        type=int,
        default=30,
        help="Minimum calibration observations for per-reach variances.",
    )
    p.add_argument(
        "--bad-quality-flag",
        type=float,
        default=3.0,
        help="reach_q value excluded from assimilation; -1 for none.",
    )
    p.add_argument(
        "--raw",
        type=Path,
        default=None,
        help="Raw dataset: with a filtered --input, keep only obs identical to the raw ones.",
    )
    p.add_argument(
        "--h-mode",
        choices=("global", "cummin", "none"),
        default="global",
        help="Recompute h_approx and manning_proxy from the filtered series.",
    )
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()
    bad_q = None if args.bad_quality_flag < 0 else args.bad_quality_flag

    files = sorted((args.input / "time_series").glob("*.nc"))
    if args.basins:
        keep = set(args.basins.read_text().split())
        files = [f for f in files if f.stem in keep]
    logger.info(
        f"{len(files)} reaches | calibration {args.cal_start} -> {args.cal_end} | "
        f"scope={args.scope} | workers={args.workers}"
    )

    cal_series: dict[str, list[tuple[str, np.ndarray]]] = {v: [] for v in VARIABLES}
    data, stats = {}, {}
    for f in files:
        dates, y = read_reach(f, bad_q, args.raw)
        cal = (dates >= args.cal_start) & (dates <= args.cal_end)
        data[f.stem] = (dates, y)
        for var in VARIABLES:
            st = stats[(f.stem, var)] = standardise(y[var], cal)
            if st is not None:
                z = calibration_series(y[var], cal, st[0], st[1])
                if np.isfinite(z).sum() >= MIN_SCALE_OBS:
                    cal_series[var].append((f.stem, z))

    pooled: dict[str, dict[str, Any]] = {}
    for var in VARIABLES:
        series = [z for _, z in cal_series[var]]
        chunks = [list(range(i, len(series), args.workers)) for i in range(args.workers)]
        with Pool(args.workers, initializer=_init_pool, initargs=(series,)) as pool:

            def objective(th: np.ndarray, chunks: list[list[int]] = chunks) -> float:
                return float(sum(pool.map(_chunk_nll, [(th, c) for c in chunks if c])))

            theta, ll, ok = fit_model(objective)
        pooled[var] = {
            "log_var_std": dict(zip(NAMES, theta.tolist(), strict=True)),
            "loglik": ll,
            "converged": ok,
            "n_reaches": len(series),
            "n_obs": int(sum(np.isfinite(z).sum() for z in series)),
        }
        v = np.exp(theta)
        logger.info(
            f"[{var}] pooled variances (std) irregular={v[0]:.3g} level={v[1]:.3g} "
            f"trend={v[2]:.3g} | logL={ll:.1f} | {len(series)} reaches"
        )

    fitted = {}
    if args.scope == "reach":
        jobs = [
            (name, var, z) for var in VARIABLES for name, z in cal_series[var] if np.isfinite(z).sum() >= args.min_obs
        ]
        with Pool(args.workers) as pool:
            for name, var, res in pool.imap_unordered(fit_reach, jobs, chunksize=2):
                fitted[(name, var)] = res

    out_ts = args.output / "time_series"
    out_ts.mkdir(parents=True, exist_ok=True)
    for item in ("attributes", "basins.txt"):
        src, dst = args.input / item, args.output / item
        if src.exists() and not dst.exists():
            (shutil.copytree if src.is_dir() else shutil.copy2)(src, dst)

    rows = []
    for f in files:
        dates, y = data[f.stem]
        with xr.open_dataset(f) as src:
            ds = src.load()
        for var in VARIABLES:
            st = stats[(f.stem, var)]
            row = {"reach": f.stem, "var": var, "n_obs_total": int(np.isfinite(y[var]).sum())}
            if st is None:
                ds[f"{var}_kf_sd"] = (("date",), np.full(len(dates), np.nan, dtype=np.float32))
                rows.append({**row, "source": "no_data"})
                continue
            c, s, scale_src = st
            if (f.stem, var) in fitted:
                theta, ll, ok = fitted[(f.stem, var)]
                source = "reach"
            else:
                theta = np.array([pooled[var]["log_var_std"][n] for n in NAMES])
                ll, ok, source = np.nan, pooled[var]["converged"], "pooled"
            level, sd = daily_filter((y[var] - c) / s, theta)
            level, sd = level * s + c, sd * s
            filled = np.where(np.isfinite(level), level, ds[var].values)
            ds[var] = (ds[var].dims, filled.astype(ds[var].dtype), ds[var].attrs)
            ds[f"{var}_kf_sd"] = (("date",), sd.astype(np.float32))
            v = np.exp(theta) * s**2
            rows.append(
                {
                    **row,
                    "source": source,
                    "scale_source": scale_src,
                    "center": c,
                    "scale": s,
                    "sigma2_irregular": v[0],
                    "sigma2_level": v[1],
                    "sigma2_trend": v[2],
                    "loglik_cal": ll,
                    "converged": ok,
                }
            )
        if args.h_mode != "none":
            h, mp = physics(
                ds["wse"].values.astype(float),
                ds["width"].values.astype(float),
                ds["slope"].values.astype(float),
                args.h_mode,
            )
            ds["h_approx"] = (("date",), h.astype(np.float32))
            ds["manning_proxy"] = (("date",), mp.astype(np.float32))
        ds.attrs["h_mode"] = args.h_mode
        ds.attrs["kalman_mle"] = (
            "local linear trend (statsmodels UnobservedComponents), MLE on SWOT innovations, filtered (causal) state"
        )
        ds.to_netcdf(out_ts / f.name)

    pd.DataFrame(rows).to_csv(args.output / "params.csv", index=False)
    meta = {
        "script": "preprocessing/kalman.py",
        "created": dt.datetime.now().isoformat(timespec="seconds"),
        "args": {k: str(v) for k, v in vars(args).items()},
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "xarray": xr.__version__,
            "statsmodels": statsmodels.__version__,
        },
        "starts_log_var": STARTS,
        "log_bounds": LOG_BOUNDS,
        "pooled": pooled,
    }
    (args.output / "run_metadata.json").write_text(json.dumps(meta, indent=2))
    logger.info(f"-> {args.output}")


if __name__ == "__main__":
    main()
