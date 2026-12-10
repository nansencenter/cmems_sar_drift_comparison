#!/usr/bin/env python3
"""
Collocate model and SAR-observed sea-ice drift.

Usage:
  python 1_collocate_model_drift.py CONFIG.toml START_DATE END_DATE MODEL_DATA_DIR [MODEL_DATA_DIR ...]
                                    [--workers N] [--overwrite] [--timing]

For every observation file (see sar_data.path, organised as yyyy/mm/*.nc) with a start date in the
period, a virtual buoy is started at each observed start position and integrated through the model
velocity field (RK2, bilinear in space, linear in time) from the observed start time to the observed
end time. Model scalars (sea ice concentration etc.) are taken at the mid-point of the integrated
trajectory and averaged over the model time levels in the trajectory period.

One netCDF file per observation file is written to MODEL_DATA_DIR/<output.subdir>/1_collocated_drift/
(under a temporary name, renamed when complete). Existing files are skipped unless --overwrite is given.
Several model directories can be given. The period is split into calendar months, and the
(directory, month) tasks are processed in parallel with --workers.

Requires: numpy, netCDF4, pyproj (and tomli on Python < 3.11)
"""
import os
import sys
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
import datetime as dt
import multiprocessing as mp

import numpy as np
from netCDF4 import Dataset, num2date, date2num
from pyproj import CRS, Transformer

from sidrift_common import (
        EPOCH,
        check_args,
        collocated_path,
        find_obs_files,
        load_config,
        log,
        make_parser,
        month_chunks,
        output_dirs,
        parse_file_times,
        read_var,
        secs,
        set_log_prefix,
        task_label,
        )

DEFAULT_OBS_PROJ = "+proj=stere +R=6370997 +lat_0=90 +lat_ts=70 +lon_0=0"


# ---------------------------------------------------------------------------
# Timing helpers
# ---------------------------------------------------------------------------

@contextmanager
def timed(tm, key):
    """Add the wall time of the with-block to tm[key] and the CPU time of this process to
    tm[key + "_cpu"]; no-op if tm is None."""
    if tm is None:
        yield
        return
    t, c = time.perf_counter(), time.process_time()
    try:
        yield
    finally:
        tm[key] += time.perf_counter() - t
        tm[key + "_cpu"] += time.process_time() - c


class Lap:
    """Adds the wall time (and CPU time, as key + "_cpu") since the previous call to tm[key];
    no-op if tm is None."""

    def __init__(self, tm):
        self.tm = tm
        self.t, self.c = time.perf_counter(), time.process_time()

    def __call__(self, key):
        now, cnow = time.perf_counter(), time.process_time()
        if self.tm is not None:
            self.tm[key] += now - self.t
            self.tm[key + "_cpu"] += cnow - self.c
        self.t, self.c = now, cnow


# ---------------------------------------------------------------------------
# Model data: grid, files, time window, interpolation
# ---------------------------------------------------------------------------

class Window:
    """Model velocity (and scalar) fields on consecutive time levels bracketing one trajectory."""

    def __init__(self, grid, t, u, v, scalars):
        self.g = grid
        self.t = t                          # (nt,) seconds since epoch
        self.fields = {"u": u, "v": v}      # lists of nt (ny, nx) float32 arrays, one per level
        self.scalars = scalars              # name -> list of (ny, nx) arrays: the levels inside [t0, t1]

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
        """Velocity component `name` ('u' or 'v') at located positions and time t (seconds since epoch)."""
        i = int(np.searchsorted(self.t, t, side="right")) - 1
        i = min(max(i, 0), len(self.t) - 2)
        w = (t - self.t[i]) / (self.t[i + 1] - self.t[i])
        w = min(max(w, 0.0), 1.0)
        f = self.fields[name]
        a = self._bilinear(f[i], loc)
        if w == 0.0:
            return a
        return (1 - w) * a + w * self._bilinear(f[i + 1], loc)

    def scalar_mean(self, name, loc):
        """Scalar at located positions, averaged over the model levels inside the trajectory period."""
        return np.mean([self._bilinear(f, loc) for f in self.scalars[name]], axis=0)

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
        self.proj4 = md["proj4_string"]
        self.time_res = float(md["time_res"])            # hours
        self.time_name = md.get("time_name", "time")
        # Averaged fields (e.g. 3-hourly means) belong at the centre of their averaging interval
        self.use_bounds = bool(md.get("time_from_bounds", True))
        self.uname = md["drift_variable_names"]["siu"]
        self.vname = md["drift_variable_names"]["siv"]
        self.lonname = md["coordinate_names"]["longitude"]
        self.latname = md["coordinate_names"]["latitude"]
        self.scalars = [(s["model_name"], s["output_name"]) for s in md.get("scalar_variable_names", [])]
        self.scalar_names = [o for _, o in self.scalars]
        self.scalar_units = {}
        self.crs = CRS.from_proj4(self.proj4)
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
            self.scalar_units = {o: getattr(ds.variables[m], "units", "1") for m, o in self.scalars}
            tv = ds.variables[self.time_name]
            bv = ds.variables.get(getattr(tv, "bounds", ""))
            if bv is not None and len(tv) > 0:
                pos = (float(tv[0]) - float(bv[0, 0])) / (float(bv[0, 1]) - float(bv[0, 0]))
                time_info = (f"time stamps sit at {pos:.2f} of the averaging interval (0 = start, 0.5 = centre, "
                             f"1 = end); using " + ("the interval centres from the bounds variable"
                                                    if self.use_bounds else "the time variable as it is"))
            else:
                time_info = "no time bounds variable; using the time variable as it is"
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
        log(f"model grid: {self.nx} x {self.ny}, spacing dx = {abs(self.dx):.1f} m, dy = {abs(self.dy):.1f} m "
            f"in the model projection; {time_info}")
        if not (np.allclose(X, xg[None, :], atol=0.01 * abs(self.dx), equal_nan=True)
                and np.allclose(Y, yg[:, None], atol=0.01 * abs(self.dy), equal_nan=True)):
            raise SystemExit("The model grid is not regular in the projection given by "
                             "model_data.proj4_string; check the projection string.")
        self.step = 3600.0 * min(self.time_res, 1.0)   # overridden from the config

    def _time_seconds(self, ds):
        """Model time levels in seconds since the epoch: the centres of the intervals in the
        time bounds variable if there is one (and time_from_bounds is on), else the time variable."""
        tv = ds.variables[self.time_name]
        cal = getattr(tv, "calendar", "standard")

        def conv(a, units):
            return np.asarray(date2num(num2date(a, units, calendar=cal), EPOCH, calendar=cal), dtype=float)

        bv = ds.variables.get(getattr(tv, "bounds", ""))
        if self.use_bounds and bv is not None:
            b = np.ma.filled(bv[:], np.nan)
            units = getattr(bv, "units", tv.units)
            return 0.5 * (conv(b[:, 0], units) + conv(b[:, 1], units))
        return conv(tv[:], tv.units)

    def _file_times(self, path):
        if path not in self._times:
            t = None
            if os.path.exists(path):
                with timed(self.timing, "model_read"), Dataset(path) as ds:
                    t = self._time_seconds(ds)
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
        while len(self._uv) > 24:           # about 3 days of 3-hourly levels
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
        while len(self._sc) > 16:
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
        inside = [lv for lv in sel if ts0 <= lv[0] <= ts1] or sel[:2]
        sc = [self._get_scalars(p, k) for _, p, k in inside]
        scalars = {name: [s[name] for s in sc] for name in self.scalar_names}
        return Window(self, t[lo:hi + 1], u, v, scalars)


# ---------------------------------------------------------------------------
# Observations (this reader is the only part that depends on the observation product)
# ---------------------------------------------------------------------------

def read_observation_dtu(path):
    """Reader for the DTU gridded SAR drift product.

    Returns (obs, None) or (None, reason). obs is a dict with lon, lat (degrees) and the start
    (x0, y0) and end (x1, y1) positions in metres in the observation projection, plus 'proj4'."""
    with Dataset(path) as ds:
        status = np.ravel(read_var(ds, "status_flag"))[0]
        if status != 0:       # NaN (masked) also ends up here
            return None, "status_flag != 0"
        lon = np.ravel(read_var(ds, "lon"))
        lat = np.ravel(read_var(ds, "lat"))
        xc = np.ravel(read_var(ds, "xc"))
        yc = np.ravel(read_var(ds, "yc"))
        dX = np.ravel(read_var(ds, "dX"))
        dY = np.ravel(read_var(ds, "dY"))
        gm = ds.variables.get("Polar_Stereographic_Grid")
        proj = getattr(gm, "proj4_string", DEFAULT_OBS_PROJ) if gm is not None else DEFAULT_OBS_PROJ
    with np.errstate(invalid="ignore"):
        lon = np.where(lon > 180, lon - 360, lon)
    idx = np.where(np.isfinite(dX) & np.isfinite(dY))[0]
    if len(idx) == 0:
        return None, "no valid displacements"
    nx, ny = len(xc), len(yc)
    xs = np.tile(xc, ny)[idx]      # x varies fastest
    ys = np.repeat(yc, nx)[idx]
    return {"lon": lon[idx], "lat": lat[idx], "proj4": proj,
            "x0": 1000.0 * xs, "y0": 1000.0 * ys,
            "x1": 1000.0 * (xs + dX[idx]), "y1": 1000.0 * (ys + dY[idx])}, None


# ---------------------------------------------------------------------------
# One observation file -> one collocated file
# ---------------------------------------------------------------------------

def write_collocated(path, data, model, t0, t1, duration, obs_path):
    n = len(data["lon"])
    with Dataset(path, "w") as ds:
        ds.createDimension("pos", n)
        ds.comment = ("One entry per observed trajectory. Displacements are in metres in the model "
                      "projection over the observed trajectory duration (duration_s).")
        ds.duration_s = float(duration)
        ds.start_time = t0.isoformat()
        ds.end_time = t1.isoformat()
        ds.obs_file = os.path.basename(obs_path)
        ds.proj4_string = model.proj4
        ds.grid_x0, ds.grid_y0 = float(model.x0), float(model.y0)
        ds.grid_dx, ds.grid_dy = float(model.dx), float(model.dy)
        ds.grid_nx, ds.grid_ny = int(model.nx), int(model.ny)
        specs = [("lon", "degrees_east", "longitude of trajectory start"),
                 ("lat", "degrees_north", "latitude of trajectory start"),
                 ("x_start", "m", "start x position in the model projection"),
                 ("y_start", "m", "start y position in the model projection"),
                 ("dx_obs", "m", "observed x displacement in the model projection"),
                 ("dy_obs", "m", "observed y displacement in the model projection"),
                 ("dx_mod", "m", "model x displacement in the model projection"),
                 ("dy_mod", "m", "model y displacement in the model projection")]
        specs += [(name, model.scalar_units.get(name, "1"),
                   f"model {name} at the trajectory mid-point, averaged over the trajectory period")
                  for name in model.scalar_names]
        for name, units, descr in specs:
            v = ds.createVariable(name, "f4", ("pos",), zlib=True, complevel=1, shuffle=True, fill_value=np.nan)
            v.units = units
            v.description = descr
            v[:] = data[name]


def process_obs_file(path, model, coll_dir, time_units, transformers, timing=None):
    """Returns the output path, or None if the file was skipped.
    If `timing` (a defaultdict(float)) is given, per-scene timings are printed and added to it."""
    tm = defaultdict(float) if timing is not None else None
    model.timing = tm
    t_start = time.perf_counter()
    out = None
    try:
        out = _process_obs_file(path, model, coll_dir, time_units, transformers, tm)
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


def _process_obs_file(path, model, coll_dir, time_units, transformers, tm):
    lap = Lap(tm)
    t0, t1 = parse_file_times(path)
    duration = (t1 - t0).total_seconds()
    if (t1.date() - t0.date()).days > 1 or duration <= 0:
        log(f"Skipping {path}: discarded, bridges a full day")
        return None
    obs, reason = read_observation_dtu(path)
    if obs is None:
        log(f"Skipping {path}: {reason}")
        return None
    lap("obs_read")

    if obs["proj4"] not in transformers:
        transformers[obs["proj4"]] = Transformer.from_crs(CRS.from_proj4(obs["proj4"]), model.crs, always_xy=True)
    tr = transformers[obs["proj4"]]
    x0, y0 = (np.asarray(a) for a in tr.transform(obs["x0"], obs["y0"]))
    x1, y1 = (np.asarray(a) for a in tr.transform(obs["x1"], obs["y1"]))
    lap("transform")

    window = model.window(t0, t1)
    if window is None:
        log(f"Skipping {path}: model data do not cover {t0} to {t1}")
        return None
    lap("window")

    xm, ym = integrate(window, x0, y0, secs(t0), secs(t1), model.step)
    loc_mid = window.locate(0.5 * (x0 + xm), 0.5 * (y0 + ym))     # scalars at the trajectory mid-point
    data = {"lon": obs["lon"], "lat": obs["lat"], "x_start": x0, "y_start": y0,
            "dx_obs": x1 - x0, "dy_obs": y1 - y0, "dx_mod": xm - x0, "dy_mod": ym - y0}
    for name in model.scalar_names:
        data[name] = window.scalar_mean(name, loc_mid)
    lap("integrate")

    # Write under a temporary name and rename when complete, so an interrupted run
    # can never leave a partial file that later runs would skip as "already done"
    out = collocated_path(coll_dir, path)
    tmp = out + ".tmp"
    try:
        write_collocated(tmp, data, model, t0, t1, duration, path)
        os.replace(tmp, out)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise
    lap("write")
    n_ok = int(np.sum(np.isfinite(xm + ym)))
    log(f"{os.path.basename(path)}: {len(x0)} trajectories, {n_ok} with valid model drift")
    return out


# ---------------------------------------------------------------------------
# One calendar month = one task (run in a worker process, or in-process for --workers 1)
# ---------------------------------------------------------------------------

_STATE = {}      # per process: ModelData and projection transformers, reused between months


def run_chunk(task):
    cfg, model_dir, coll_dir, cs, ce, opts = task
    set_log_prefix(f"[{task_label(model_dir, cs, opts['multi'])}] " if opts["prefix"] else "")
    time_units = cfg["output"]["time_units"]
    timing = defaultdict(float) if opts["timing"] else None

    if _STATE.get("dir") != model_dir:       # new model directory: drop the previous model and its caches
        _STATE.clear()
        _STATE["dir"] = model_dir
        t = time.perf_counter()
        model = ModelData(model_dir, cfg["model_data"], cs, ce)
        step_h = float(cfg.get("integration", {}).get("step_hours", min(1.0, model.time_res)))
        model.step = 3600.0 * min(step_h, model.time_res)
        _STATE["model"], _STATE["transformers"] = model, {}
        if timing is not None:
            timing["model_init"] += time.perf_counter() - t
    model, transformers = _STATE["model"], _STATE["transformers"]

    obs_files = find_obs_files(cfg["sar_data"]["path"], cs, ce)
    todo = [p for p in obs_files if opts["overwrite"] or not os.path.exists(collocated_path(coll_dir, p))]
    log(f"{cs} to {ce}: {len(obs_files)} observation files, {len(todo)} to process")
    n_new = sum(1 for p in todo if process_obs_file(p, model, coll_dir, time_units, transformers, timing))
    return {"dir": model_dir, "cs": cs, "n_files": len(obs_files), "n_new": n_new,
            "timing": dict(timing) if timing else None}


def print_timing(tm, t_wall, workers):
    n = int(tm["scenes"])
    if n == 0:
        print(f"\nTiming: no scenes were processed (existing files are skipped; use --overwrite to recompute), "
              f"wall time {t_wall:.1f} s.")
        return
    tot = max(tm["total"], 1e-9)
    g = lambda k: (tm[k], tm[k + "_cpu"])
    rows = [("read observations",) + g("obs_read"), ("project observations",) + g("transform"),
            ("read model levels (I/O)",) + g("model_read"),
            ("assemble model window", tm["window"] - tm["model_read"], tm["window_cpu"] - tm["model_read_cpu"]),
            ("integrate",) + g("integrate"), ("write collocated file",) + g("write")]
    print(f"\nTiming: {n} scenes processed, wall time {t_wall:.1f} s with {workers} worker(s)."
          f"\nThe rows are summed over workers (model grid setup {tm['model_init']:.1f} s not included).")
    print("  cpu/wall near 100 %: the process was computing (or busy in the kernel);"
          " well below: it was waiting (I/O) or not scheduled\n")
    print(f"  {'':26s} {'wall':>9s} {'cpu':>9s} {'cpu/wall':>9s} {'share':>7s} {'per scene':>10s}")
    for name, w, c in rows:
        print(f"  {name:26s} {w:8.2f}s {c:8.2f}s {100 * c / max(w, 1e-9):8.0f}% "
              f"{100 * w / tot:6.1f}% {w / n:9.3f}s")
    print(f"  model levels read from disk: {int(tm['levels_read'])}, served from cache: "
          f"{int(tm['levels_cached'])}")


def main():
    ap = make_parser("Collocate model drift with SAR-observed drift trajectories.")
    ap.add_argument("--timing", action="store_true", help="print timing per scene and a summary") # TODO always on
    args = ap.parse_args()
    check_args(ap, args)

    cfg = load_config(args.config)
    all_dirs = {d: output_dirs(cfg, d) for d in args.model_data_dirs}
    chunks = month_chunks(args.start_date, args.end_date)
    tasks = [(d, cs, ce) for d in args.model_data_dirs for cs, ce in chunks]      # directory-major order
    n_workers = min(args.workers, len(tasks))
    multi = len(args.model_data_dirs) > 1
    opts = {"overwrite": args.overwrite, "timing": args.timing, "prefix": n_workers > 1 or multi, "multi": multi}
    jobs = [(cfg, d, all_dirs[d]["coll"], cs, ce, opts) for d, cs, ce in tasks]
    print(f"{len(args.model_data_dirs)} model director{'ies' if multi else 'y'}, {len(chunks)} month(s), "
          f"{n_workers} worker(s)")

    t_wall = time.perf_counter()
    results = []
    if n_workers > 1:
        # "spawn": each worker is a fresh process with its own netCDF/HDF5 state
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
            futures = [ex.submit(run_chunk, j) for j in jobs]
            try:
                for fut in as_completed(futures):
                    results.append(fut.result())
            except BaseException:
                for fut in futures:
                    fut.cancel()
                raise
    else:
        results = [run_chunk(j) for j in jobs]
    t_wall = time.perf_counter() - t_wall

    for d in args.model_data_dirs:
        rs = [r for r in results if r["dir"] == d]
        print(f"{d}: {sum(r['n_new'] for r in rs)} scenes collocated, {sum(r['n_files'] for r in rs)} "
              f"observation files in the period; output in {all_dirs[d]['coll']}")
    if args.timing:
        total = defaultdict(float)
        for r in results:
            for k, v in (r["timing"] or {}).items():
                total[k] += v
        print_timing(total, t_wall, n_workers)


if __name__ == "__main__":
    main()
