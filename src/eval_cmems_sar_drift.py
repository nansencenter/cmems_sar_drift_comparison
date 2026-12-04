#!/usr/bin/env python3
"""
Evaluate model sea-ice drift against DTU SAR-based gridded drift observations.

Usage:
  python sidrift_eval.py CONFIG.toml MODEL_DATA_DIR START_DATE END_DATE [--workers N] [--overwrite]
                         [--stats-only] [--timing]

  CONFIG.toml     see config_example.toml
  MODEL_DATA_DIR  directory with model files (located through model_data.name_mask)
  START_DATE      first trajectory start date to include (YYYY-MM-DD, inclusive)
  END_DATE        last trajectory start date to include (YYYY-MM-DD, inclusive)
  --workers N     process N calendar months in parallel (default 1)

The period is split into calendar months, which are independent tasks. For each month:

 1. Matchup: for every observation file, a virtual buoy is started at each observed start
    position and integrated through the model velocity field (RK2, bilinear in space, linear
    in time) from the observed start time to the observed end time. One netCDF file per
    observation file is written to MODEL_DATA_DIR/<output.subdir>/matchup/<obs name>_eval.nc
    (under a temporary name, renamed when complete). Existing files are skipped.
 2. Statistics: daily error statistics for the month are computed from the matchup files, one
    day at a time, and written to <output.subdir>/monthly/eval_cmems_sar_drift_<first>-<last>_errors.nc.

Finally the monthly statistics are combined into one time series,
<output.subdir>/eval_cmems_sar_drift_<start>-<end>_errors.nc.

Requires: numpy, netCDF4, pyproj (and tomli on Python < 3.11)
"""
import argparse
import datetime as dt
import glob
import os
import re
import sys
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import multiprocessing as mp

import numpy as np
from netCDF4 import Dataset, num2date, date2num
from pyproj import CRS, Transformer

try:
    import tomllib
except ModuleNotFoundError:          # Python < 3.11
    import tomli as tomllib

EPOCH = "seconds since 1970-01-01 00:00:00"
FILE_PREFIX = "eval_cmems_sar_drift"      # prefix of the *_errors.nc files
DEFAULT_OBS_PROJ = "+proj=stere +R=6370997 +lat_0=90 +lat_ts=70 +lon_0=0"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

_LOG_PREFIX = ""


def log(*args):
    """print() with a per-worker prefix; flushed so output from parallel workers stays readable."""
    sys.stdout.write(_LOG_PREFIX + " ".join(str(a) for a in args) + "\n")   # one write: no interleaving
    sys.stdout.flush()


@contextmanager
def timed(tm, key):
    """Add the elapsed time of the with-block to tm[key]; no-op if tm is None."""
    if tm is None:
        yield
        return
    t = time.perf_counter()
    try:
        yield
    finally:
        tm[key] += time.perf_counter() - t


class Lap:
    """Adds the time since the previous call to tm[key]; no-op if tm is None."""

    def __init__(self, tm):
        self.tm = tm
        self.t = time.perf_counter()

    def __call__(self, key):
        now = time.perf_counter()
        if self.tm is not None:
            self.tm[key] += now - self.t
        self.t = now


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


def find_obs_files(obs_dir, start, end):
    """Observation files in obs_dir/yyyy/mm/ whose start date lies in [start, end]."""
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
                print(f"Skipping {f}: cannot parse dates from file name")
                continue
            if start <= t0.date() <= end:
                found[f] = t0
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return sorted(found, key=lambda f: (found[f], f))


def assign_sectors(lon, bounds):
    """1-based sector numbers from longitude. Boundaries ascending in (-180, 180]:
    sector 1 is (bounds[-1], bounds[0]], sector k is (bounds[k-2], bounds[k-1]]."""
    sector = np.zeros(len(lon), dtype=int)
    with np.errstate(invalid="ignore"):
        sector[(lon <= bounds[0]) | (lon > bounds[-1])] = 1
        for s in range(2, len(bounds) + 1):
            sector[(lon > bounds[s - 2]) & (lon <= bounds[s - 1])] = s
    return sector


def safe_div(num, den):
    out = np.full(np.shape(num), np.nan)
    ok = den > 0
    out[ok] = num[ok] / den[ok]
    return out


def write_table(path, columns, header=None):
    """Space separated rows, 'NA' for NaN."""
    with open(path, "w") as f:
        if header:
            f.write("# " + header + "\n")
        for row in zip(*columns):
            f.write(" ".join("NA" if not np.isfinite(v) else f"{v:.7g}" for v in row) + "\n")


# ---------------------------------------------------------------------------
# Model data: grid, daily files, time window, interpolation
# ---------------------------------------------------------------------------

class Window:
    """Model velocity (and scalar) fields on consecutive time levels bracketing one trajectory."""

    def __init__(self, grid, t, u, v, scalars):
        self.g = grid
        self.t = t                          # (nt,) seconds since epoch
        self.fields = {"u": u, "v": v}      # lists of nt (ny, nx) float32 arrays, one per level
        self.scalars = scalars              # name -> list of 2 (ny, nx) arrays: levels t[0] and t[1] only

    def locate(self, x, y):
        """Fractional grid indices -> (ix, iy, ax, ay, ok); strictly inside the grid only."""
        g = self.g
        fx = (x - g.x0) / g.dx
        fy = (y - g.y0) / g.dy
        with np.errstate(invalid="ignore"):
            ok = (fx >= 0) & (fx <= g.nx - 1) & (fy >= 0) & (fy <= g.ny - 1)
        fx = np.where(ok, fx, 0.0)
        fy = np.where(ok, fy, 0.0)
        ix = np.minimum(np.floor(fx).astype(int), g.nx - 2)
        iy = np.minimum(np.floor(fy).astype(int), g.ny - 2)
        return ix, iy, fx - ix, fy - iy, ok

    @staticmethod
    def _bilinear(field, loc):
        ix, iy, ax, ay, ok = loc
        v = ((1 - ay) * ((1 - ax) * field[iy, ix] + ax * field[iy, ix + 1])
             + ay * ((1 - ax) * field[iy + 1, ix] + ax * field[iy + 1, ix + 1]))
        # A masked (NaN) corner makes the result NaN: strict, no coastal extrapolation
        return np.where(ok, v, np.nan)

    def sample(self, name, loc, t):
        """Field `name` at located positions and time t (seconds since epoch)."""
        i = int(np.searchsorted(self.t, t, side="right")) - 1
        i = min(max(i, 0), len(self.t) - 2)
        w = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        w = min(max(w, 0.0), 1.0)
        f = self.fields[name]
        a = self._bilinear(f[i], loc)
        if w == 0.0:
            return a
        return (1 - w) * a + w * self._bilinear(f[i + 1], loc)

    def sample_scalar(self, name, loc, t):
        """Scalar field at located positions and time t, with t[0] <= t <= t[1]."""
        w = min(max((t - self.t[0]) / (self.t[1] - self.t[0]), 0.0), 1.0)
        f = self.scalars[name]
        a = self._bilinear(f[0], loc)
        return a if w == 0.0 else (1 - w) * a + w * self._bilinear(f[1], loc)

    def velocity(self, x, y, t):
        loc = self.locate(x, y)
        return self.sample("u", loc, t), self.sample("v", loc, t)


def integrate(window, x0, y0, t0, t1, step):
    """Midpoint (RK2) integration of buoy positions from t0 to t1 (seconds).
    Positions that leave the grid or reach masked cells become NaN and stay NaN."""
    n = max(1, int(np.ceil((t1 - t0) / step - 1e-9)))
    h = (t1 - t0) / n
    x, y = x0.copy(), y0.copy()
    for k in range(n):
        tk = t0 + k * h
        u1, v1 = window.velocity(x, y, tk)
        u2, v2 = window.velocity(x + 0.5 * h * u1, y + 0.5 * h * v1, tk + 0.5 * h)
        x = x + h * u2
        y = y + h * v2
    return x, y


class ModelData:
    def __init__(self, root, md, start, end):
        self.root = root
        self.mask = md["name_mask"]
        self.time_res = float(md["time_res"])            # hours
        self.time_name = md.get("time_name", "time")
        self.uname = md["drift_variable_names"]["siu"]
        self.vname = md["drift_variable_names"]["siv"]
        self.lonname = md["coordinate_names"]["longitude"]
        self.latname = md["coordinate_names"]["latitude"]
        self.scalars = [(s["model_name"], s["output_name"]) for s in md.get("scalar_variable_names", [])]
        self.scalar_names = [o for _, o in self.scalars]
        self.crs = CRS.from_proj4(md["proj4_string"])
        self.timing = None        # set to a dict to collect timings
        self._times = {}          # path -> time levels (seconds since epoch), None if no file
        self._uv = OrderedDict()  # (path, level) -> (u, v), LRU
        self._sc = OrderedDict()  # (path, level) -> {output_name: field}, LRU

        # Grid from the first model file found around the requested period
        first = None
        for k in range(-1, (end - start).days + 2):
            p = self.day_path(start + dt.timedelta(days=k))
            if os.path.exists(p):
                first = p
                break
        if first is None:
            raise SystemExit(f"No model files found in {root} (name_mask {self.mask}) "
                             f"for {start} to {end}")
        self._init_grid(first)

    def day_path(self, d):
        return os.path.join(self.root, dt.datetime(d.year, d.month, d.day).strftime(self.mask))

    def _init_grid(self, path):
        with Dataset(path) as ds:
            lon = np.squeeze(read_var(ds, self.lonname))
            lat = np.squeeze(read_var(ds, self.latname))
        if lon.ndim == 1:
            lon, lat = np.meshgrid(lon, lat)
        tr = Transformer.from_crs(self.crs.geodetic_crs, self.crs, always_xy=True)
        X, Y = tr.transform(lon, lat)
        X, Y = np.asarray(X), np.asarray(Y)
        self.ny, self.nx = X.shape
        xg, yg = np.nanmean(X, axis=0), np.nanmean(Y, axis=1)
        self.dx = (xg[-1] - xg[0]) / (self.nx - 1)
        self.dy = (yg[-1] - yg[0]) / (self.ny - 1)
        self.x0, self.y0 = xg[0], yg[0]
        if not (np.allclose(X, xg[None, :], atol=0.01 * abs(self.dx), equal_nan=True)
                and np.allclose(Y, yg[:, None], atol=0.01 * abs(self.dy), equal_nan=True)):
            raise SystemExit("The model grid is not regular in the projection given by "
                             "model_data.proj4_string; check the projection string.")
        self.step = 3600.0 * min(self.time_res, 1.0)   # overridden by main() from config

    def _file_times(self, path):
        if path not in self._times:
            t = None
            if os.path.exists(path):
                with timed(self.timing, "model_read"), Dataset(path) as ds:
                    tv = ds.variables[self.time_name]
                    cal = getattr(tv, "calendar", "standard")
                    t = np.asarray(date2num(num2date(tv[:], tv.units, calendar=cal), EPOCH, calendar=cal),
                                   dtype=float)
            self._times[path] = t
        return self._times[path]

    @staticmethod
    def _read_level(ds, name, k):
        a = np.ma.filled(np.ma.asarray(ds.variables[name][k]).astype(np.float32), np.nan)
        return a[0] if a.ndim == 3 else a          # drop a singleton level axis

    def _get_uv(self, path, k):
        key = (path, k)
        if key in self._uv:
            self._uv.move_to_end(key)
            if self.timing is not None:
                self.timing["levels_cached"] += 1
            return self._uv[key]
        if self.timing is not None:
            self.timing["levels_read"] += 1
        with timed(self.timing, "model_read"), Dataset(path) as ds:
            val = (self._read_level(ds, self.uname, k), self._read_level(ds, self.vname, k))
        self._uv[key] = val
        while len(self._uv) > 40:           # a few days of 3-hourly levels
            self._uv.popitem(last=False)
        return val

    def _get_scalars(self, path, k):
        key = (path, k)
        if key in self._sc:
            self._sc.move_to_end(key)
            return self._sc[key]
        with timed(self.timing, "model_read"), Dataset(path) as ds:
            val = {o: self._read_level(ds, m, k) for m, o in self.scalars}
        self._sc[key] = val
        while len(self._sc) > 6:
            self._sc.popitem(last=False)
        return val

    def window(self, t0, t1):
        """Model time levels covering [t0, t1] (python datetimes), or None if not covered.
        Works for any file length (daily, monthly, ...): only the needed levels are read,
        and recently used levels are cached because neighbouring scenes overlap in time."""
        ts0, ts1 = secs(t0), secs(t1)
        d0, d1 = t0.date(), t1.date()
        days = [d0 + dt.timedelta(days=k) for k in range(-1, (d1 - d0).days + 2)]
        levels = []                                  # (time, path, level index)
        for path in dict.fromkeys(self.day_path(d) for d in days):
            t = self._file_times(path)
            if t is not None:
                levels += [(float(tt), path, k) for k, tt in enumerate(t)]
        levels.sort(key=lambda a: a[0])
        uniq = []                                    # drop duplicate times across files
        for lv in levels:
            if not uniq or lv[0] > uniq[-1][0]:
                uniq.append(lv)
        if len(uniq) < 2:
            return None
        t = np.array([lv[0] for lv in uniq])
        if t[0] > ts0 or t[-1] < ts1:
            return None
        lo = int(np.searchsorted(t, ts0, side="right")) - 1
        hi = int(np.searchsorted(t, ts1, side="left"))
        sel = uniq[lo:hi + 1]
        # Lists of the cached level arrays: no copying, neighbouring scenes share the same arrays
        uv = [self._get_uv(p, k) for _, p, k in sel]
        u = [a for a, _ in uv]
        v = [b for _, b in uv]
        scalars = {name: [self._get_scalars(p, k)[name] for _, p, k in sel[:2]]
                   for name in self.scalar_names}
        return Window(self, t[lo:hi + 1], u, v, scalars)


# ---------------------------------------------------------------------------
# Stage 1: matchup
# ---------------------------------------------------------------------------

def write_matchup(path, time_units, t0, t1, duration, data, scalar_names):
    n = len(data["x_start"])
    with Dataset(path, "w") as ds:
        ds.createDimension("pos", n)
        for name, t in (("time_start", t0), ("time_end", t1)):
            v = ds.createVariable(name, "f8", ())
            v.units = time_units
            v[...] = date2num(t, time_units)
        ds.duration_s = float(duration)
        ds.comment = ("Displacements are over the observed trajectory duration (duration_s), "
                      "in metres in the model projection.")

        def put(name, arr, dtype, units, long_name):
            v = ds.createVariable(name, dtype, ("pos",), fill_value=np.nan if dtype[0] == "f" else None)
            v.units = units
            v.long_name = long_name
            v[:] = arr

        put("lon", data["lon"], "f4", "degrees_east", "longitude of trajectory start")
        put("lat", data["lat"], "f4", "degrees_north", "latitude of trajectory start")
        put("x_start", data["x_start"], "f8", "m", "start x position in model projection")
        put("y_start", data["y_start"], "f8", "m", "start y position in model projection")
        put("dx_obs", data["dx_obs"], "f8", "m", "observed x displacement in model projection")
        put("dy_obs", data["dy_obs"], "f8", "m", "observed y displacement in model projection")
        put("dx_mod", data["dx_mod"], "f8", "m", "model x displacement in model projection")
        put("dy_mod", data["dy_mod"], "f8", "m", "model y displacement in model projection")
        if "sector" in data:
            put("sector", data["sector"], "i2", "1", "longitude sector number (1-based)")
        for name in scalar_names:
            put(name, data[name], "f4", "1", f"model {name} at trajectory start")


def process_obs_file(path, model, lon_bounds, outdir, time_units, transformers, timing=None):
    """Returns the output path, or None if the file was skipped.
    If `timing` (a defaultdict(float)) is given, per-scene timings are printed and added to it."""
    tm = defaultdict(float) if timing is not None else None
    model.timing = tm
    t_start = time.perf_counter()
    out = None
    try:
        out = _process_obs_file(path, model, lon_bounds, outdir, time_units, transformers, tm)
        return out
    finally:
        model.timing = None
        if tm is not None:
            tm["total"] = time.perf_counter() - t_start
            tm["scenes"] = 1.0 if out else 0.0
            if out:
                log("    timing: obs {:.2f}s  transform {:.2f}s  model read {:.2f}s  window other {:.2f}s  "
                      "integrate {:.2f}s  write {:.2f}s".format(
                          tm["obs_read"], tm["transform"], tm["model_read"],
                          tm["window"] - tm["model_read"], tm["integrate"], tm["write"]))
            for k, v in tm.items():
                timing[k] += v


def _process_obs_file(path, model, lon_bounds, outdir, time_units, transformers, tm):
    lap = Lap(tm)
    t0, t1 = parse_file_times(path)
    duration = (t1 - t0).total_seconds()
    if (t1.date() - t0.date()).days > 1 or duration <= 0:
        log(f"Skipping {path}: discarded, bridges a full day")
        return None

    with Dataset(path) as ds:
        status = np.ravel(read_var(ds, "status_flag"))[0]
        if status != 0:       # NaN (masked) also ends up here
            log(f"Skipping {path}: status_flag != 0")
            return None
        lon = np.ravel(read_var(ds, "lon"))
        lat = np.ravel(read_var(ds, "lat"))
        xc = np.ravel(read_var(ds, "xc"))
        yc = np.ravel(read_var(ds, "yc"))
        dX = np.ravel(read_var(ds, "dX"))
        dY = np.ravel(read_var(ds, "dY"))
        gm = ds.variables.get("Polar_Stereographic_Grid")
        obs_proj = getattr(gm, "proj4_string", DEFAULT_OBS_PROJ) if gm is not None else DEFAULT_OBS_PROJ

    lap("obs_read")
    with np.errstate(invalid="ignore"):
        lon = np.where(lon > 180, lon - 360, lon)
    idx = np.where(np.isfinite(dX) & np.isfinite(dY))[0]
    if len(idx) == 0:
        log(f"Skipping {path}: no valid displacements")
        return None

    nx, ny = len(xc), len(yc)
    xs = np.tile(xc, ny)[idx]      # x varies fastest
    ys = np.repeat(yc, nx)[idx]
    xe, ye = xs + dX[idx], ys + dY[idx]      # km, observation projection

    if obs_proj not in transformers:
        transformers[obs_proj] = Transformer.from_crs(CRS.from_proj4(obs_proj), model.crs, always_xy=True)
    tr = transformers[obs_proj]
    x0, y0 = (np.asarray(a) for a in tr.transform(1000.0 * xs, 1000.0 * ys))
    x1, y1 = (np.asarray(a) for a in tr.transform(1000.0 * xe, 1000.0 * ye))

    lap("transform")
    window = model.window(t0, t1)
    if window is None:
        log(f"Skipping {path}: model data do not cover {t0} to {t1}")
        return None

    lap("window")
    xm, ym = integrate(window, x0, y0, secs(t0), secs(t1), model.step)
    loc0 = window.locate(x0, y0)

    data = {
        "lon": lon[idx], "lat": lat[idx], "x_start": x0, "y_start": y0,
        "dx_obs": x1 - x0, "dy_obs": y1 - y0, "dx_mod": xm - x0, "dy_mod": ym - y0,
    }
    if lon_bounds is not None:
        data["sector"] = assign_sectors(lon[idx], lon_bounds)
    for name in model.scalar_names:
        data[name] = window.sample_scalar(name, loc0, secs(t0))

    lap("integrate")
    stem = os.path.splitext(os.path.basename(path))[0]
    out = os.path.join(outdir, stem + "_eval.nc")
    # Write under a temporary name and rename when complete, so an interrupted run
    # can never leave a partial file that later runs would skip as "already done"
    tmp = out + ".tmp"
    try:
        write_matchup(tmp, time_units, t0, t1, duration, data, model.scalar_names)
        os.replace(tmp, out)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    lap("write")
    n_ok = int(np.sum(np.isfinite(xm + ym)))
    log(f"{os.path.basename(path)}: {len(idx)} trajectories, {n_ok} with valid model drift")
    return out


# ---------------------------------------------------------------------------
# Stage 2: statistics
# ---------------------------------------------------------------------------

ERROR_VARS = {   # same names and definitions as compare_mod_obs() in the IABP comparison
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


def error_stats(dxo, dyo, dxm, dym):
    """Error metrics for a set of trajectories (displacements in km/day, finite values only)."""
    n = len(dxo)
    if n == 0:
        return {k: (0 if k == "trajectory_count" else np.nan) for k in ERROR_VARS}
    rms = lambda x: np.sqrt(np.mean(x ** 2))
    Lo, Lm = np.hypot(dxo, dyo), np.hypot(dxm, dym)
    out = {
        "rms_drift_mod": rms(Lm),
        "rms_drift_obs": rms(Lo),
        # estimate uncertainty from the spread of the observations (normalised to 1 direction)
        "rms_drift_uncert_obs": np.hypot(np.std(dxo), np.std(dyo)) / np.sqrt(2),
    }
    for v, diff in (("drift", Lm - Lo), ("dX", dxm - dxo), ("dY", dym - dyo)):
        out[f"bias_{v}"] = np.mean(diff)
        out[f"std_diff_{v}"] = np.std(diff)
        out[f"rmse_{v}"] = rms(diff)
    out["trajectory_error"] = rms(np.hypot(dxm - dxo, dym - dyo))
    out["trajectory_count"] = n
    return out


def month_chunks(start, end):
    """Split [start, end] into (first, last) date pairs, one per calendar month."""
    chunks, d = [], start
    while d <= end:
        nxt = dt.date(d.year + (d.month == 12), d.month % 12 + 1, 1)
        chunks.append((d, min(end, nxt - dt.timedelta(days=1))))
        d = nxt
    return chunks


def read_day(files, n_sectors):
    """Valid drift components (km/day, standardised to 24 h) of all trajectories in the given
    matchup files: [dx_obs, dy_obs, dx_mod, dy_mod, sector or None]."""
    parts = []
    for f in files:
        with Dataset(f) as ds:
            scale = 0.001 * 86400.0 / float(ds.duration_s)
            dxo, dyo = read_var(ds, "dx_obs") * scale, read_var(ds, "dy_obs") * scale
            dxm, dym = read_var(ds, "dx_mod") * scale, read_var(ds, "dy_mod") * scale
            sector = np.ma.filled(ds.variables["sector"][:], 0).astype(int) if n_sectors else None
        ok = np.isfinite(dxo + dyo + dxm + dym)
        parts.append([dxo[ok], dyo[ok], dxm[ok], dym[ok], sector[ok] if n_sectors else None])
    if not parts:
        return [np.array([])] * 4 + [np.array([], dtype=int) if n_sectors else None]
    return [np.concatenate([p[k] for p in parts]) if parts[0][k] is not None else None for k in range(5)]


def chunk_stats(matchup_dir, cs, ce, n_sectors):
    """Daily error statistics for trajectories starting in [cs, ce], read from the matchup files
    one day at a time (bounded memory). Returns (all_stats, sec_stats) as dicts of arrays with
    time as last axis, or None if there are no matchup files in the period."""
    dates = [cs + dt.timedelta(days=i) for i in range((ce - cs).days + 1)]
    files_by_day = defaultdict(list)
    for f in glob.glob(os.path.join(matchup_dir, "*_eval.nc")):
        t0, _ = parse_file_times(f)
        if t0 is not None and cs <= t0.date() <= ce:
            files_by_day[t0.date()].append(f)
    if not files_by_day:
        return None
    res_all, res_sec = [], [[] for _ in range(n_sectors)]
    for d in dates:
        a = read_day(sorted(files_by_day.get(d, [])), n_sectors)
        res_all.append(error_stats(*a[:4]))
        for s in range(n_sectors):
            if len(a[0]):
                m = a[4] == s + 1
                res_sec[s].append(error_stats(*[x[m] for x in a[:4]]))
            else:
                res_sec[s].append(error_stats(*a[:4]))
    all_stats = {n: np.array([r[n] for r in res_all]) for n in ERROR_VARS}
    sec_stats = ({n: np.array([[r[n] for r in rs] for rs in res_sec]) for n in ERROR_VARS}
                 if n_sectors else None)
    return all_stats, sec_stats


def write_errors(path, start, end, time_units, all_stats, sec_stats, lon_bounds):
    """Write the daily error statistics (see ERROR_VARS) for start..end to a netCDF file."""
    dates = [start + dt.timedelta(days=i) for i in range((end - start).days + 1)]
    days = np.array([date2num(dt.datetime(d.year, d.month, d.day), time_units) for d in dates])
    tmp = path + ".tmp"      # renamed when complete, so a failed run keeps the old file
    try:
        with Dataset(tmp, "w") as ds:
            ds.title = "Sea-ice drift errors, model vs. SAR-based observations"
            ds.start_date = start.isoformat()
            ds.end_date = end.isoformat()
            ds.comment = ("Trajectories are attributed to the date of their start. Displacements are "
                          "standardised to 24 h; only trajectories with valid observed and modelled "
                          "drift are used. Variables with suffix _sector have dimensions (sector, time).")
            ds.createDimension("time", len(dates))
            tv = ds.createVariable("time", "f8", ("time",))
            tv.units = time_units
            tv.standard_name = "time"
            tv[:] = days

            def put(name, data, dims, descr):
                if name.startswith("trajectory_count"):
                    v = ds.createVariable(name, "i4", dims)
                    v[...] = np.asarray(data).astype(int)
                    v.units = "1"
                else:
                    v = ds.createVariable(name, "f8", dims, fill_value=np.nan)
                    v[...] = data
                    v.units = "km/day"
                v.description = descr

            for name, descr in ERROR_VARS.items():
                put(name, all_stats[name], ("time",), descr)
            if sec_stats is not None:
                ds.createDimension("sector", len(lon_bounds))
                sv = ds.createVariable("lon_boundaries", "f8", ("sector",))
                sv.units = "degrees_east"
                sv.long_name = "upper longitude boundary of each sector; sector 1 is (last, first]"
                sv[:] = lon_bounds
                for name, descr in ERROR_VARS.items():
                    put(name + "_sector", sec_stats[name], ("sector", "time"), descr)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def combine_errors(path, start, end, time_units, lon_bounds, month_results):
    """Combine the monthly statistics files into one time series covering start..end.
    Days without data (e.g. months without observations) get count 0 and missing values."""
    nt = (end - start).days + 1
    n_sectors = 0 if lon_bounds is None else len(lon_bounds)
    blank = lambda n, *shape: (np.zeros(shape + (nt,)) if n == "trajectory_count"
                               else np.full(shape + (nt,), np.nan))
    all_stats = {n: blank(n) for n in ERROR_VARS}
    sec_stats = {n: blank(n, n_sectors) for n in ERROR_VARS} if n_sectors else None
    for r in month_results:
        if r["path"] is None:
            continue
        lo = (r["cs"] - start).days
        hi = lo + (r["ce"] - r["cs"]).days + 1
        with Dataset(r["path"]) as ds:
            for n in ERROR_VARS:
                all_stats[n][lo:hi] = np.ma.filled(ds[n][:].astype(float), np.nan)
                if n_sectors:
                    sec_stats[n][:, lo:hi] = np.ma.filled(ds[n + "_sector"][:].astype(float), np.nan)
    write_errors(path, start, end, time_units, all_stats, sec_stats, lon_bounds)


# ---------------------------------------------------------------------------
# One calendar month = one task (run in a worker process, or in-process for --workers 1)
# ---------------------------------------------------------------------------

_STATE = {}      # per process: ModelData and projection transformers, reused between months


def run_chunk(task):
    global _LOG_PREFIX
    cfg, model_dir, outdir, cs, ce, opts = task
    mdir = os.path.join(outdir, "matchup")      # per-scene matchup files
    _LOG_PREFIX = f"[{cs:%Y-%m}] " if opts["prefix"] else ""
    subdir, time_units = cfg["output"]["subdir"], cfg["output"]["time_units"]
    lon_bounds = (np.array(cfg["sectors"]["lon_boundaries"], dtype=float) if "sectors" in cfg else None)
    n_sectors = 0 if lon_bounds is None else len(lon_bounds)
    timing = defaultdict(float) if opts["timing"] else None
    n_new = 0

    if not opts["stats_only"]:
        if "model" not in _STATE:
            t = time.perf_counter()
            md = cfg["model_data"]
            model = ModelData(model_dir, md, cs, ce)
            step_h = float(cfg.get("integration", {}).get("step_hours", min(1.0, model.time_res)))
            model.step = 3600.0 * min(step_h, model.time_res)
            _STATE["model"], _STATE["transformers"] = model, {}
            if timing is not None:
                timing["model_init"] += time.perf_counter() - t
        model, transformers = _STATE["model"], _STATE["transformers"]

        obs_files = find_obs_files(cfg["sar_data"]["path"], cs, ce)
        todo = [p for p in obs_files
                if opts["overwrite"] or not os.path.exists(
                    os.path.join(mdir, os.path.splitext(os.path.basename(p))[0] + "_eval.nc"))]
        log(f"{cs} to {ce}: {len(obs_files)} observation files, {len(todo)} to process")
        for path in todo:
            if process_obs_file(path, model, lon_bounds, mdir, time_units, transformers, timing):
                n_new += 1

    # Monthly statistics: recomputed when scenes were (re)computed or the file is missing
    mpath = os.path.join(outdir, "monthly", f"{subdir}_{cs:%Y%m%d}-{ce:%Y%m%d}_errors.nc")
    if opts["stats_only"] or opts["overwrite"] or n_new > 0 or not os.path.exists(mpath):
        t = time.perf_counter()
        res = chunk_stats(mdir, cs, ce, n_sectors)
        if res is None:
            mpath = None
        else:
            write_errors(mpath, cs, ce, time_units, res[0], res[1], lon_bounds)
        if timing is not None:
            timing["stats"] += time.perf_counter() - t
    return {"cs": cs, "ce": ce, "path": mpath, "n_new": n_new, "timing": dict(timing) if timing else None}


# ---------------------------------------------------------------------------

def print_timing(tm, t_wall, workers):
    n = max(int(tm["scenes"]), 1)
    tot = max(tm["total"], 1e-9)
    rows = [("read observations", tm["obs_read"]), ("project observations", tm["transform"]),
            ("read model levels (I/O)", tm["model_read"]),
            ("assemble model window", tm["window"] - tm["model_read"]),
            ("integrate", tm["integrate"]), ("write matchup file", tm["write"])]
    print(f"\nTiming: {int(tm['scenes'])} scenes processed, wall time {t_wall:.1f} s with {workers} worker(s)."
          f"\nThe rows below are summed over workers (model grid setup {tm['model_init']:.1f} s not included):")
    for name, v in rows:
        print(f"  {name:26s} {v:8.2f} s  {100 * v / tot:5.1f} %  {v / n:7.3f} s/scene")
    print(f"  monthly statistics         {tm['stats']:8.2f} s")
    print(f"  model levels read from disk: {int(tm['levels_read'])}, served from cache: "
          f"{int(tm['levels_cached'])}")


def main():
    ap = argparse.ArgumentParser(description="Evaluate model sea-ice drift against SAR-based observations.")
    ap.add_argument("config", help="TOML configuration file")
    ap.add_argument("model_data_dir", help="directory with model files")
    ap.add_argument("start_date", type=dt.date.fromisoformat, help="first start date, YYYY-MM-DD (inclusive)")
    ap.add_argument("end_date", type=dt.date.fromisoformat, help="last start date, YYYY-MM-DD (inclusive)")
    ap.add_argument("--workers", type=int, default=1, help="number of calendar months processed in parallel")
    ap.add_argument("--overwrite", action="store_true", help="recompute existing matchup files")
    ap.add_argument("--timing", action="store_true", help="print timing per scene and a summary")
    ap.add_argument("--stats-only", action="store_true", help="skip matchup, only recompute statistics")
    args = ap.parse_args()
    if args.end_date < args.start_date:
        ap.error("end_date is before start_date")
    if args.workers < 1:
        ap.error("--workers must be at least 1")

    with open(args.config, "rb") as f:
        cfg = tomllib.load(f)
    if not any(s.get("output_name") == "sic_mod"
               for s in cfg["model_data"].get("scalar_variable_names", [])):
        sys.exit("config: model_data.scalar_variable_names must include output_name = \"sic_mod\"")
    subdir = cfg["output"]["subdir"]
    outdir = os.path.join(args.model_data_dir, subdir)
    for sub in ("matchup", "monthly"):
        os.makedirs(os.path.join(outdir, sub), exist_ok=True)
    lon_bounds = (np.array(cfg["sectors"]["lon_boundaries"], dtype=float) if "sectors" in cfg else None)

    chunks = month_chunks(args.start_date, args.end_date)
    n_workers = min(args.workers, len(chunks))
    opts = {"overwrite": args.overwrite, "stats_only": args.stats_only, "timing": args.timing,
            "prefix": n_workers > 1}
    tasks = [(cfg, args.model_data_dir, outdir, cs, ce, opts) for cs, ce in chunks]
    print(f"{len(chunks)} month(s), {n_workers} worker(s)")

    t_wall = time.perf_counter()
    results = {}
    if n_workers > 1:
        # "spawn": each worker is a fresh process with its own netCDF/HDF5 state
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
            futures = [ex.submit(run_chunk, t) for t in tasks]
            try:
                for fut in as_completed(futures):
                    r = fut.result()
                    results[r["cs"]] = r
            except BaseException:
                for fut in futures:
                    fut.cancel()
                raise
    else:
        for t in tasks:
            r = run_chunk(t)
            results[r["cs"]] = r
    t_wall = time.perf_counter() - t_wall
    month_results = [results[cs] for cs, _ in chunks]

    if args.timing and not args.stats_only:
        total = defaultdict(float)
        for r in month_results:
            for k, v in (r["timing"] or {}).items():
                total[k] += v
        print_timing(total, t_wall, n_workers)

    t_comb = time.perf_counter()
    out_path = os.path.join(outdir, f"{FILE_PREFIX}_{args.start_date:%Y%m%d}-{args.end_date:%Y%m%d}_errors.nc")
    combine_errors(out_path, args.start_date, args.end_date, cfg["output"]["time_units"], month_results)
    print(f"Statistics written to {out_path}")
    if args.timing:
        print(f"Combining the monthly statistics: {time.perf_counter() - t_comb:.1f} s")


if __name__ == "__main__":
    main()
