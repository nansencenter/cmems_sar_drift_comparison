"""
Shared code for the SAR sea-ice drift evaluation:
  1_collocate_model_drift.py   model drift integrated along each observed SAR trajectory
  2_plot_maps_heat_maps.py     monthly heatmaps, maps and summaries; optional scene figures
  3_save_stats.py              error statistics time series (with and without the hot-region filter)

Conventions
-----------
* Drifts are standardised to 24 h and expressed in km/day.
* "Bearing" is the angle from the map's vertical (+y of the model projection), clockwise positive.
* Bias is model minus observation (positive: the model is faster).
"""
import argparse
import datetime as dt
import glob
import os
import re
import sys
from collections import OrderedDict
from scipy import ndimage

import numpy as np
from netCDF4 import Dataset

try:
    import tomllib
except ModuleNotFoundError:          # Python < 3.11
    import tomli as tomllib

EPOCH = "seconds since 1970-01-01 00:00:00"
FILE_PREFIX = "eval_cmems_sar_drift"      # prefix of the statistics files
DIR_COLLOCATED = "1_collocated_drift"
DIR_MAPS = "2_maps_heatmaps"
DIR_SERIES = "3_time_series"


# ---------------------------------------------------------------------------
# Logging, command line, configuration
# ---------------------------------------------------------------------------

_LOG_PREFIX = ""


def set_log_prefix(prefix):
    global _LOG_PREFIX
    _LOG_PREFIX = prefix


def log(*args):
    """print() with a per-worker prefix; one write per message so parallel output stays readable."""
    sys.stdout.write(_LOG_PREFIX + " ".join(str(a) for a in args) + "\n")
    sys.stdout.flush()


def make_parser(description, workers=True, overwrite=True):
    ap = argparse.ArgumentParser(description=description)
    ap.add_argument("config", help="TOML configuration file")
    ap.add_argument("start_date", type=dt.date.fromisoformat, help="first start date, YYYY-MM-DD (inclusive)")
    ap.add_argument("end_date", type=dt.date.fromisoformat, help="last start date, YYYY-MM-DD (inclusive)")
    ap.add_argument("model_data_dirs", nargs="+", metavar="model_data_dir",
                    help="one or more model results directories; results go to <dir>/<output.subdir>/")
    if workers:
        ap.add_argument("--workers", type=int, default=1,
                        help="number of (directory, calendar month) tasks processed in parallel")
    if overwrite:
        ap.add_argument("--overwrite", action="store_true", help="recompute existing output")
    return ap


def check_args(ap, args):
    if args.end_date < args.start_date:
        ap.error("end_date is before start_date")
    if getattr(args, "workers", 1) < 1:
        ap.error("--workers must be at least 1")
    missing = [d for d in args.model_data_dirs if not os.path.isdir(d)]
    if missing:
        ap.error("not a directory: " + ", ".join(missing))


def task_label(model_dir, cs, multi):
    """Log prefix for a (directory, month) task."""
    return f"{os.path.basename(os.path.normpath(model_dir))} {cs:%Y-%m}" if multi else f"{cs:%Y-%m}"


DEFAULTS = {
    "filters": {"sic_threshold": 0.15, "max_velocity": 30.0},          # max_velocity: observed, km/day
    "integration": {},
    "hot_region": {"enabled": False, "percentile": 70.0},
    "plot": {
        "heatmaps": True,
        "num_bins_heatmaps": 50,
        "direction_heatmaps": True,
        "num_r_bins_heatmaps": 50,
        "num_th_bins_heatmaps": 180,
        "bias_maps": True,
        "scalar_histograms": True,
        "scene_plots": False,
        "coastlines": True,
        "arrow_stride": 0,
        "bias_range": 4.0,
        "min_count_month": 3,
        "min_count_scene": 1,
        "zoom_out_scene": 3,
        },
    "time_series": {"group_by_month": False, "grouping_interval_days": 1, "min_count": 50},
}


def load_config(path):
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    for section, defaults in DEFAULTS.items():
        cfg[section] = {**defaults, **cfg.get(section, {})}
    scal = cfg["model_data"].get("scalar_variable_names", [])
    if not any(s.get("output_name") == "sic_mod" for s in scal):
        sys.exit("config: model_data.scalar_variable_names must include output_name = \"sic_mod\"")
    return cfg


def scalar_names(cfg):
    return [s["output_name"] for s in cfg["model_data"].get("scalar_variable_names", [])]


def output_dirs(cfg, model_dir):
    root = os.path.join(model_dir, cfg["output"]["subdir"])
    dirs = {"root": root, "coll": os.path.join(root, DIR_COLLOCATED),
            "maps": os.path.join(root, DIR_MAPS), "series": os.path.join(root, DIR_SERIES)}
    for d in dirs.values():
        os.makedirs(d, exist_ok=True)
    return dirs


# ---------------------------------------------------------------------------
# Files and dates
# ---------------------------------------------------------------------------

def secs(t):
    """Python datetime (UTC) -> seconds since 1970-01-01."""
    return (t - dt.datetime(1970, 1, 1)).total_seconds()


def parse_file_times(path):
    """Start/end datetimes from a file name containing 'YYYYMMDDHHMMSS-YYYYMMDDHHMMSS'
    (the 12-digit form without seconds is also accepted). Returns (None, None) if absent."""
    name = os.path.basename(path)
    m = re.search(r"(?<!\d)(\d{14})-(\d{14})(?!\d)", name)
    fmt = "%Y%m%d%H%M%S"
    if not m:
        m = re.search(r"(?<!\d)(\d{12})-(\d{12})(?!\d)", name)
        fmt = "%Y%m%d%H%M"
    if not m:
        return None, None
    return dt.datetime.strptime(m.group(1), fmt), dt.datetime.strptime(m.group(2), fmt)


def read_var(ds, name, *index):
    """Read a netCDF variable as float64 with masked values -> NaN."""
    v = ds.variables[name]
    arr = v[index] if index else v[:]
    return np.ma.filled(np.ma.asarray(arr).astype(float), np.nan)


def month_chunks(start, end):
    """Split [start, end] into (first, last) date pairs, one per calendar month."""
    chunks, d = [], start
    while d <= end:
        nxt = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        chunks.append((d, min(end, nxt - dt.timedelta(days=1))))
        d = nxt
    return chunks


def find_obs_files(obs_dir, start, end):
    """Observation files in obs_dir/yyyy/mm/ whose start date lies in [start, end], by start time."""
    # Scan every month touched by [start - 1 day, end + 1 day], so files are
    # found whether they are filed under their start month or their end month.
    d0 = start - dt.timedelta(days=1)
    d1 = end + dt.timedelta(days=1)
    y, m = d0.year, d0.month
    found = {}
    while (y, m) <= (d1.year, d1.month):
        for f in glob.glob(os.path.join(obs_dir, f"{y:04d}", f"{m:02d}", "*.nc")):
            t0, _ = parse_file_times(f)
            if t0 is None:
                log(f"Skipping {f}: cannot parse dates from file name")
                continue
            if start <= t0.date() <= end:
                found[f] = t0
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return sorted(found, key=lambda f: (found[f], f))


def collocated_path(coll_dir, obs_path):
    return os.path.join(coll_dir, os.path.splitext(os.path.basename(obs_path))[0] + "_eval.nc")


def find_collocated_files(coll_dir, start, end):
    """Collocated files whose trajectory start date lies in [start, end], sorted by start time."""
    found = {}
    for f in glob.glob(os.path.join(coll_dir, "*_eval.nc")):
        t0, _ = parse_file_times(f)
        if t0 is not None and start <= t0.date() <= end:
            found[f] = t0
    return sorted(found, key=lambda f: (found[f], f))


# ---------------------------------------------------------------------------
# Reading collocated files, filters, grid
# ---------------------------------------------------------------------------

def bin_edges(cfg):
    """Drift speed bin edges (km/day) for the heatmaps. Set max velocity and number of bins in the config file."""
    return np.linspace(0, cfg["filters"]["max_velocity"], cfg["plot"]["num_bins_heatmaps"])


def polar_bin_edges(cfg):
    """Bin edges for the polar heatmaps. Set number of bins in ratio and theta coordinates in the config file."""
    r_edges = np.linspace(0.01, 2, cfg["plot"]["num_r_bins_heatmaps"])
    th_edges = np.linspace(0, 2 * np.pi, cfg["plot"]["num_th_bins_heatmaps"])
    return r_edges, th_edges


def bearing(dx, dy):
    """Angle from the vertical (+y), clockwise positive, in radians."""
    return np.arctan2(dx, dy)


class Grid:
    """The model grid (regular in the model projection), from the attributes of a collocated file."""

    def __init__(self, attrs):
        self.proj4 = str(attrs["proj4_string"])
        self.x0, self.y0 = float(attrs["grid_x0"]), float(attrs["grid_y0"])
        self.dx, self.dy = float(attrs["grid_dx"]), float(attrs["grid_dy"])
        self.nx, self.ny = int(attrs["grid_nx"]), int(attrs["grid_ny"])

    def cell_index(self, x, y):
        """Flat index (iy * nx + ix) of the nearest grid cell, -1 outside the grid."""
        ix = np.rint((x - self.x0) / self.dx)
        iy = np.rint((y - self.y0) / self.dy)
        with np.errstate(invalid="ignore"):
            ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        return np.where(ok, np.nan_to_num(iy) * self.nx + np.nan_to_num(ix), -1).astype(np.int64)

    def x_centres(self):
        return self.x0 + self.dx * np.arange(self.nx)

    def y_centres(self):
        return self.y0 + self.dy * np.arange(self.ny)


def read_collocated(path, cfg):
    """Read one collocated file: valid trajectories (finite drift, model concentration above the
    threshold, observed speed below the limit) with drifts in km/day.

    Returns a dict with dXo, dYo, dXm, dYm, Lo, Lm (km/day), x, y (m, model projection), lon, lat,
    the scalar variables, 'n_all' (all trajectories in the file), 'attrs' and 'units'."""
    names = scalar_names(cfg)
    with Dataset(path) as ds:
        scale = 0.001 * 86400.0 / float(ds.duration_s)       # m over the trajectory -> km/day
        raw = {k: read_var(ds, k) for k in ("dx_obs", "dy_obs", "dx_mod", "dy_mod", "x_start", "y_start",
                                             "lon", "lat")}
        scal = {n: read_var(ds, n) for n in names}
        attrs = {k: ds.getncattr(k) for k in ds.ncattrs()}
        units = {n: getattr(ds.variables[n], "units", "1") for n in names}
    dXo, dYo = raw["dx_obs"] * scale, raw["dy_obs"] * scale
    dXm, dYm = raw["dx_mod"] * scale, raw["dy_mod"] * scale
    Lo, Lm = np.hypot(dXo, dYo), np.hypot(dXm, dYm)
    f = cfg["filters"]
    with np.errstate(invalid="ignore"):
        valid = (np.isfinite(dXo + dYo + dXm + dYm) & (scal["sic_mod"] > f["sic_threshold"])
                 & (Lo < f["max_velocity"]))
    out = {"dXo": dXo, "dYo": dYo, "dXm": dXm, "dYm": dYm, "Lo": Lo, "Lm": Lm,
           "x": raw["x_start"], "y": raw["y_start"], "lon": raw["lon"], "lat": raw["lat"], **scal}
    out = {k: v[valid] for k, v in out.items()}
    out.update(n_all=int(valid.size), attrs=attrs, units=units)
    return out


def hot_mask(counts, hot_percentile, n_iter_open_close=2, structure=None):
    """Mask the densest bins, adding bins until they reach the target mass."""
    mass_fraction = hot_percentile / 100
    if not 0 < mass_fraction <= 1:
        raise ValueError("mass_fraction must be in (0, 1]")

    flat = counts.ravel()
    occupied = np.flatnonzero(flat > 0)
    mask_flat = np.zeros(flat.size, dtype=bool)

    if occupied.size == 0:
        return mask_flat.reshape(counts.shape)

    # Stable ordering makes the choice reproducible if bins tie.
    order = occupied[np.argsort(-flat[occupied], kind="stable")]
    cumulative = np.cumsum(flat[order])
    n_bins = np.searchsorted(
        cumulative, mass_fraction * cumulative[-1], side="left"
    ) + 1

    mask_flat[order[:n_bins]] = True
    mask = mask_flat.reshape(counts.shape)

    # Clean hot region (fill small holes/rm small patches)
    if structure is None:
        structure = ndimage.generate_binary_structure(2, 1)
    for _ in range(n_iter_open_close):
        mask = ndimage.binary_opening(mask, structure=structure) # erode then dilate, to remove small hot patches
        mask = ndimage.binary_closing(mask, structure=structure) # dilate then erode, to fill small holes in hot region

    # Get biggest region
    labels, n_labels = ndimage.label(mask, structure=structure)
    if n_labels:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0  # Exclude background
        mask = labels == sizes.argmax()
    return mask


# ---------------------------------------------------------------------------
# Error statistics from additive sums (same definitions as compare_mod_obs in the IABP comparison)
# ---------------------------------------------------------------------------

ERROR_VARS = {
    "rms_drift_mod": "RMS drift from model",
    "rms_drift_obs": "RMS drift from observation",
    "rms_drift_uncert_obs": "RMS observation error",
}
for _v in ("drift", "dX", "dY"):
    ERROR_VARS[f"bias_{_v}"] = f"difference (model - obs) in mean {_v}"
    ERROR_VARS[f"std_diff_{_v}"] = f"Std. dev. of difference in {_v} (debiased RMSE)"
    ERROR_VARS[f"rmse_{_v}"] = f"RMSE in {_v}"
ERROR_VARS["trajectory_error"] = "RMS distance between drift end-points for model and obs"
ERROR_VARS["trajectory_count"] = "number of trajectories with valid observed and modelled drift"

SUM_NAMES = ["n", "Lm", "Lm2", "Lo", "Lo2", "dXo", "dXo2", "dYo", "dYo2",
             "dd", "dd2", "ddx", "ddx2", "ddy", "ddy2"]


def point_sums(Lm, Lo, dXm, dXo, dYm, dYo):
    """The additive sums (see SUM_NAMES) over a set of valid trajectories."""
    dd, ddx, ddy = Lm - Lo, dXm - dXo, dYm - dYo
    return np.array([len(Lm), Lm.sum(), (Lm ** 2).sum(), Lo.sum(), (Lo ** 2).sum(),
                     dXo.sum(), (dXo ** 2).sum(), dYo.sum(), (dYo ** 2).sum(),
                     dd.sum(), (dd ** 2).sum(), ddx.sum(), (ddx ** 2).sum(), ddy.sum(), (ddy ** 2).sum()])


def stats_from_sums(sums):
    """Error statistics (ERROR_VARS) from sums with shape (len(SUM_NAMES), ...); NaN where n == 0."""
    S = dict(zip(SUM_NAMES, np.asarray(sums, dtype=float)))
    n = S["n"]
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = lambda k: S[k] / n
        std = lambda k, k2: np.sqrt(np.maximum(S[k2] / n - (S[k] / n) ** 2, 0.0))
        out = {
            "rms_drift_mod": np.sqrt(mean("Lm2")),
            "rms_drift_obs": np.sqrt(mean("Lo2")),
            "rms_drift_uncert_obs": np.hypot(std("dXo", "dXo2"), std("dYo", "dYo2")) / np.sqrt(2),
        }
        for v, k in (("drift", "dd"), ("dX", "ddx"), ("dY", "ddy")):
            out[f"bias_{v}"] = mean(k)
            out[f"std_diff_{v}"] = std(k, k + "2")
            out[f"rmse_{v}"] = np.sqrt(mean(k + "2"))
        out["trajectory_error"] = np.sqrt((S["ddx2"] + S["ddy2"]) / n)
    out["trajectory_count"] = n
    return out


def title_stats(sums):
    """Count, bias, RMSE, r-squared and RMS trajectory error of a single set of sums (for plot titles)."""
    S = dict(zip(SUM_NAMES, np.asarray(sums, dtype=float)))
    n = S["n"]
    if n == 0:
        return None
    rmse = np.sqrt(S["dd2"] / n)
    var_obs = S["Lo2"] / n - (S["Lo"] / n) ** 2
    return {"count": int(n), "bias": S["dd"] / n, "rmse": rmse,
            "r_squared": 1 - rmse ** 2 / var_obs if var_obs > 0 else np.nan,
            "traj_error": np.sqrt((S["ddx2"] + S["ddy2"]) / n)}
