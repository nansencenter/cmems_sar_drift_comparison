#!/usr/bin/env python3
"""
Monthly summaries, heatmaps and maps of the collocated model/SAR drift, and optional scene figures.

Usage:
  python 2_plot_maps_heat_maps.py CONFIG.toml START_DATE END_DATE MODEL_DATA_DIR [MODEL_DATA_DIR ...]
                                  [--workers N] [--overwrite] [--scenes] [--no-plots] [--timing]

The period is split into calendar months, and the (directory, month) tasks run in parallel with --workers.
For each month the collocated files of
<subdir>/1_collocated_drift are streamed once or twice, one scene at a time, so memory does not grow with
the number of trajectories:

  pass 1  2D speed histogram (model vs observed), polar histogram (speed ratio vs direction difference),
          daily error sums and gridded sums on the model grid
  pass 2  (hot_region.enabled) with the hot region taken from the pass-1 histogram: daily error sums for
          the hot points, gridded bias for hot points, scalar histograms for hot and cold points

and written to <subdir>/2_maps_heatmaps/summary_<first>-<last>.nc. The figures are made from that file:

  heatmap_*.png        model vs observed drift speed, with the hot-region contour
  heatmap_dirn_*.png   polar heatmap of speed ratio and direction difference
  bias_maps_*.png      mean drift bias per model grid cell: all, hot and cold points
  mean_maps_*.png      monthly means per model grid cell: bias with direction differences, model and
                       observed drift (colour: speed, arrows: direction)
  scalar_histograms_*.png   histograms of the model scalars for hot and cold points

--scenes (or plot.scene_plots = true) also makes one figure per scene in <subdir>/2_maps_heatmaps/scenes/.

Conventions: drifts in km/day; bias = model minus observation (positive: the model is faster); arrow
angles are measured from the vertical, clockwise positive.
"""
import datetime as dt
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np
from netCDF4 import Dataset, date2num

from sidrift_common import (
        SUM_NAMES,
        Grid,
        bearing,
        bin_edges,
        polar_bin_edges,
        check_args,
        find_collocated_files,
        hot_mask,
        load_config,
        log,
        make_parser,
        month_chunks,
        output_dirs,
        parse_file_times,
        point_sums,
        read_collocated,
        read_var,
        scalar_names,
        set_log_prefix,
        task_label,
        title_stats,
        )

CELL_NAMES = ["cnt", "sdXm", "sdYm", "sdXo", "sdYo", "sLm", "sLo"]    # gridded sums, all points
N_SCALAR_BINS = 30


# ---------------------------------------------------------------------------
# Gridded sums (sparse per scene, dense per month)
# ---------------------------------------------------------------------------

def cell_weights(d):
    return {"cnt": np.ones_like(d["Lm"]), "sdXm": d["dXm"], "sdYm": d["dYm"], "sdXo": d["dXo"],
            "sdYo": d["dYo"], "sLm": d["Lm"], "sLo": d["Lo"]}


def sparse_cell_sums(grid, d, weights):
    """Sums of the weights per occupied model grid cell. Returns (flat cell indices, {name: sums})."""
    idx = grid.cell_index(d["x"], d["y"])
    m = idx >= 0
    if not m.any():
        return np.zeros(0, dtype=np.int64), {k: np.zeros(0) for k in weights}
    uniq, inv = np.unique(idx[m], return_inverse=True)
    return uniq, {k: np.bincount(inv, weights=w[m], minlength=len(uniq)) for k, w in weights.items()}


# ---------------------------------------------------------------------------
# Monthly summary: pass 1 and pass 2
# ---------------------------------------------------------------------------

def build_summary(files, cs, ce, cfg):

    edges = bin_edges(cfg)
    polar_r_edges, polar_th_edges = polar_bin_edges(cfg)

    nbins = len(edges) - 1
    days = [cs + dt.timedelta(days=k) for k in range((ce - cs).days + 1)]
    day_index = {d: i for i, d in enumerate(days)}
    names = scalar_names(cfg)
    hot_on = bool(cfg["hot_region"]["enabled"])
    t_start = time.perf_counter()

    summary = {
            "hist": np.zeros((nbins, nbins)),
            "polar": np.zeros((len(polar_th_edges) - 1, len(polar_r_edges) - 1)),
             "sums_all": np.zeros((len(SUM_NAMES), len(days))),
             "sums_hot": np.zeros((len(SUM_NAMES), len(days))),
             "n_all": 0,
             "n_valid": 0,
             "grid": None,
             "cells": {},
             "cells_hot": {},
             "units": {},
             "attrs": {},
             "smin": {n: np.inf for n in names},
             "smax": {n: -np.inf for n in names},
             "bin_edges": edges,
             "polar_ratio_edges": polar_r_edges,
             "polar_theta_edges": polar_th_edges,
             }

    # ---- pass 1
    for f in files:
        d = read_collocated(f, cfg)
        summary["n_all"] += d["n_all"]
        n = len(d["Lm"])
        if summary["grid"] is None:
            summary["grid"] = Grid(d["attrs"])
            summary["units"] = d["units"]
            summary["attrs"] = {k: d["attrs"][k] for k in ("proj4_string", "grid_x0", "grid_y0", "grid_dx", "grid_dy",
                                                    "grid_nx", "grid_ny")}
            size = summary["grid"].nx * summary["grid"].ny
            summary["cells"] = {k: np.zeros(size) for k in CELL_NAMES}
            summary["cells_hot"] = {k: np.zeros(size) for k in ("cnt", "sbias")}
        if n == 0:
            continue
        summary["n_valid"] += n
        i_day = day_index[parse_file_times(f)[0].date()]
        summary["hist"] += np.histogram2d(d["Lm"], d["Lo"], bins=[edges, edges])[0]
        sel = d["Lo"] > 0.01
        ratio = d["Lm"][sel] / d["Lo"][sel]
        dth = np.mod(bearing(d["dXm"][sel], d["dYm"][sel]) - bearing(d["dXo"][sel], d["dYo"][sel]), 2 * np.pi)
        summary["polar"] += np.histogram2d(dth, ratio, bins=[polar_th_edges, polar_r_edges])[0]
        summary["sums_all"][:, i_day] += point_sums(d["Lm"], d["Lo"], d["dXm"], d["dXo"], d["dYm"], d["dYo"])
        uniq, sums = sparse_cell_sums(summary["grid"], d, cell_weights(d))
        for k in CELL_NAMES:
            summary["cells"][k][uniq] += sums[k]
        for nme in names:
            summary["smin"][nme] = min(summary["smin"][nme], np.nanmin(d[nme])) if np.isfinite(d[nme]).any() else summary["smin"][nme]
            summary["smax"][nme] = max(summary["smax"][nme], np.nanmax(d[nme])) if np.isfinite(d[nme]).any() else summary["smax"][nme]

    summary["t_pass1"] = time.perf_counter() - t_start
    summary["hot_region_mask"] = hot_mask(summary["hist"], cfg["hot_region"]["percentile"]) if hot_on else np.ones(summary["hist"].shape, dtype=bool)
    if hot_on and summary["n_valid"] > 0:
        hot = summary["hot_region_mask"]
        print(summary["hist"][hot].min())
        print(summary["hist"][hot].max())
        log(f"  hot region (percentile {cfg['hot_region']['percentile']} of the non-empty bins): threshold "
            f"counts; {int(hot.sum())} of {int((summary['hist'] > 0).sum())} non-empty bins, "
            f"{100.0 * summary['hist'][hot].sum() / summary['hist'].sum():.0f} % of the {summary['n_valid']} valid points")
    summary["sc_edges"] = {n: (np.linspace(summary["smin"][n], summary["smax"][n], N_SCALAR_BINS + 1)
                         if np.isfinite(summary["smin"][n]) and summary["smax"][n] > summary["smin"][n] else None) for n in names}
    summary["sc_hot"] = {n: np.zeros(N_SCALAR_BINS) for n in names}
    summary["sc_cold"] = {n: np.zeros(N_SCALAR_BINS) for n in names}

    # ---- pass 2: hot region
    if hot_on and summary["n_valid"] > 0:
        def points_in_hot_bins(Lm, Lo, hot_bin_mask, edges):
            """Return a 1D mask identifying points that fall in selected 2D bins."""
            nbins = len(edges) - 1

            i_mod = np.digitize(Lm, edges) - 1
            i_obs = np.digitize(Lo, edges) - 1

            # Match the clipping behavior of the old hot_mask.
            i_mod = np.clip(i_mod, 0, nbins - 1)
            i_obs = np.clip(i_obs, 0, nbins - 1)

            return hot_bin_mask[i_mod, i_obs]

        for f in files:
            d = read_collocated(f, cfg)
            if len(d["Lm"]) == 0:
                continue
            hm = points_in_hot_bins(d["Lm"], d["Lo"], summary["hot_region_mask"], edges)

            i_day = day_index[parse_file_times(f)[0].date()]
            if hm.any():
                summary["sums_hot"][:, i_day] += point_sums(d["Lm"][hm], d["Lo"][hm], d["dXm"][hm], d["dXo"][hm],
                                                     d["dYm"][hm], d["dYo"][hm])
                dh = {k: v[hm] for k, v in d.items() if isinstance(v, np.ndarray)}
                uniq, sums = sparse_cell_sums(summary["grid"], dh, {"cnt": np.ones_like(dh["Lm"]),
                                                              "sbias": dh["Lm"] - dh["Lo"]})
                for k in ("cnt", "sbias"):
                    summary["cells_hot"][k][uniq] += sums[k]
            for nme in names:
                e = summary["sc_edges"][nme]
                if e is None:
                    continue
                summary["sc_hot"][nme] += np.histogram(d[nme][hm], bins=e)[0]
                summary["sc_cold"][nme] += np.histogram(d[nme][~hm], bins=e)[0]
    summary["t_pass2"] = time.perf_counter() - t_start - summary["t_pass1"]
    return summary


def write_summary(path, summary, cs, ce, cfg, n_files):
    time_units = cfg["output"]["time_units"]
    days = [cs + dt.timedelta(days=k) for k in range((ce - cs).days + 1)]
    g = summary["grid"]
    tmp = path + ".tmp"
    try:
        with Dataset(tmp, "w") as ds:
            ds.title = "Monthly summary of collocated model and SAR drift"
            ds.first_date, ds.last_date = cs.isoformat(), ce.isoformat()
            ds.n_files, ds.n_trajectories, ds.n_valid = n_files, summary["n_all"], summary["n_valid"]
            ds.hot_region_enabled = int(bool(cfg["hot_region"]["enabled"]))
            ds.hot_region_percentile = float(cfg["hot_region"]["percentile"])
            ds.sic_threshold = float(cfg["filters"]["sic_threshold"])
            ds.max_velocity = float(cfg["filters"]["max_velocity"])
            ds.scalar_names = ",".join(scalar_names(cfg))
            ds.sum_names = ",".join(SUM_NAMES)
            for k, v in summary["attrs"].items():
                ds.setncattr(k, v)
            nbins = summary["hist"].shape[0]
            polar_r_edges = summary["polar_ratio_edges"]
            polar_th_edges = summary["polar_theta_edges"]
            for name, size in (("bin_mod", nbins), ("bin_obs", nbins), ("bin_edge", nbins + 1), ("day", len(days)),
                               ("sum", len(SUM_NAMES)), ("theta", len(polar_th_edges) - 1),
                               ("ratio", len(polar_r_edges) - 1), ("theta_edge", len(polar_th_edges)),
                               ("ratio_edge", len(polar_r_edges)), ("y", g.ny), ("x", g.nx),
                               ("sbin", N_SCALAR_BINS), ("sbin_edge", N_SCALAR_BINS + 1)):
                ds.createDimension(name, size)

            def put(name, dims, data, dtype="f8", **attrs):
                v = ds.createVariable(name, dtype, dims, zlib=True, complevel=4)
                v[:] = data
                for k, a in attrs.items():
                    v.setncattr(k, a)

            put("time", ("day",), [date2num(dt.datetime(d.year, d.month, d.day), time_units) for d in days],
                units=time_units)
            put("bin_edges", ("bin_edge",), summary["bin_edges"], units="km/day")
            put("hist", ("bin_mod", "bin_obs"), summary["hist"], description="counts; rows: model speed, columns: observed speed")
            put("hot_region_mask", ("bin_mod", "bin_obs"), summary["hot_region_mask"], description="mask for hot region of histogram; rows: model speed, columns: observed speed")
            put("polar_hist", ("theta", "ratio"), summary["polar"])
            put("polar_theta_edges", ("theta_edge",), polar_th_edges, units="1")
            put("polar_ratio_edges", ("ratio_edge",), polar_r_edges, units="1")
            put("sums_all", ("sum", "day"), summary["sums_all"])
            put("sums_hot", ("sum", "day"), summary["sums_hot"])
            for k, a in summary["cells"].items():
                put(f"cell_{k}", ("y", "x"), a.reshape(g.ny, g.nx), dtype="f4")
            for k, a in summary["cells_hot"].items():
                put(f"cell_hot_{k}", ("y", "x"), a.reshape(g.ny, g.nx), dtype="f4")
            for n, e in summary["sc_edges"].items():
                if e is not None:
                    put(f"scalar_{n}_edges", ("sbin_edge",), e, units=summary["units"].get(n, "1"))
                    put(f"scalar_{n}_hot", ("sbin",), summary["sc_hot"][n])
                    put(f"scalar_{n}_cold", ("sbin",), summary["sc_cold"][n])
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def load_summary(path, cfg):
    summary = {}
    with Dataset(path) as ds:
        summary["attrs"] = {k: ds.getncattr(k) for k in ds.ncattrs()}
        for k in ("hist", "hot_region_mask", "polar_hist", "sums_all", "sums_hot", "bin_edges", "time", "polar_ratio_edges", "polar_theta_edges"):
            summary[k] = read_var(ds, k)
        summary["cells"] = {k: read_var(ds, f"cell_{k}") for k in CELL_NAMES}
        summary["cells_hot"] = {k: read_var(ds, f"cell_hot_{k}") for k in ("cnt", "sbias")}
        summary["scalars"] = {}
        for n in scalar_names(cfg):
            if f"scalar_{n}_edges" in ds.variables:
                summary["scalars"][n] = {"edges": read_var(ds, f"scalar_{n}_edges"), "hot": read_var(ds, f"scalar_{n}_hot"),
                                   "cold": read_var(ds, f"scalar_{n}_cold"),
                                   "units": getattr(ds.variables[f"scalar_{n}_edges"], "units", "1")}
    summary["grid"] = Grid(summary["attrs"])
    return summary


def summary_is_current(path, files, cfg):
    """True if the summary exists, was made from these files (none newer than it) and with the same
    settings that it depends on: hot region (on/off, percentile), filters, scalars."""
    if not os.path.exists(path):
        return False
    try:
        with Dataset(path) as ds:
            same = (int(ds.n_files) == len(files)
                    and int(ds.hot_region_enabled) == int(bool(cfg["hot_region"]["enabled"]))
                    and np.isclose(float(ds.hot_region_percentile), float(cfg["hot_region"]["percentile"]))
                    and np.isclose(float(ds.sic_threshold), float(cfg["filters"]["sic_threshold"]))
                    and np.isclose(float(ds.max_velocity), float(cfg["filters"]["max_velocity"]))
                    and str(ds.scalar_names) == ",".join(scalar_names(cfg)))
    except Exception:
        return False
    return same and os.path.getmtime(path) >= max(os.path.getmtime(f) for f in files)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

_COAST = {"ok": True}
_CRS_CACHE = {}


def get_pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def get_cmap_balance():
    try:
        from cmocean import cm
        return cm.balance
    except Exception:
        return "RdBu_r"


def cartopy_crs(proj4):
    """cartopy CRS equivalent to a stereographic proj4 string (None if cartopy or the parsing is unavailable)."""
    if proj4 in _CRS_CACHE:
        return _CRS_CACHE[proj4]
    crs = None
    try:
        import cartopy.crs as ccrs
        from pyproj import CRS
        p = CRS.from_proj4(proj4).to_dict()
        if p.get("proj") == "stere":
            a = p.get("a", p.get("R"))
            b = p.get("b", p.get("R", a))
            globe = ccrs.Globe(semimajor_axis=a, semiminor_axis=b, ellipse=None)
            crs = ccrs.Stereographic(central_latitude=p.get("lat_0", 90), central_longitude=p.get("lon_0", 0),
                                     true_scale_latitude=p.get("lat_ts"), false_easting=p.get("x_0", 0),
                                     false_northing=p.get("y_0", 0), globe=globe)
    except Exception:
        crs = None
    _CRS_CACHE[proj4] = crs
    return crs


def make_axes(fig, spec, grid, cfg, extent, gridlines=False):
    """Axes in the model projection (a cartopy map if available) with extent [x0, x1, y0, y1] in metres."""
    crs = cartopy_crs(grid.proj4)
    if crs is not None:
        ax = fig.add_subplot(spec, projection=crs)
        ax.set_extent(extent, crs=crs)
        if gridlines:
            draw_lonlat_grid(ax, grid, extent)
        if cfg["plot"]["coastlines"] and _COAST["ok"]:
            try:
                import cartopy.feature as cf
                ax.add_feature(cf.LAND, zorder=0)
                ax.coastlines(resolution="50m")
            except Exception as e:           # e.g. no network for the Natural Earth data
                _COAST["ok"] = False
                log(f"Warning: coastlines not drawn ({type(e).__name__}); set plot.coastlines = false to silence")
        return ax
    ax = fig.add_subplot(spec)
    ax.set_xlim(extent[0], extent[1])
    ax.set_ylim(extent[2], extent[3])
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    if gridlines:
        draw_lonlat_grid(ax, grid, extent)
    return ax


def crop_dense(cells, grid, min_count, margin=3):
    """Crop dense gridded sums (flat arrays) to the occupied bounding box. Returns (dict of 2D arrays, (i0, j0))."""
    cnt = cells["cnt"].reshape(grid.ny, grid.nx)
    occ = np.argwhere(cnt >= min_count)
    if len(occ) == 0:
        return None, None
    (iy0, ix0), (iy1, ix1) = occ.min(axis=0), occ.max(axis=0)
    iy0, ix0 = max(iy0 - margin, 0), max(ix0 - margin, 0)
    iy1, ix1 = min(iy1 + margin + 1, grid.ny), min(ix1 + margin + 1, grid.nx)
    return {k: v.reshape(grid.ny, grid.nx)[iy0:iy1, ix0:ix1].astype(float) for k, v in cells.items()}, (iy0, ix0)


def crop_sparse(uniq, sums, grid, margin=3):
    """Same as crop_dense for sparse sums (occupied cells only)."""
    if len(uniq) == 0:
        return None, None
    iy, ix = uniq // grid.nx, uniq % grid.nx
    iy0, ix0 = max(iy.min() - margin, 0), max(ix.min() - margin, 0)
    iy1, ix1 = min(iy.max() + margin + 1, grid.ny), min(ix.max() + margin + 1, grid.nx)
    out = {}
    for k, s in sums.items():
        a = np.zeros((iy1 - iy0, ix1 - ix0))
        a[iy - iy0, ix - ix0] = s
        out[k] = a
    return out, (iy0, ix0)


def block_sum(a, s):
    ny, nx = a.shape
    ny2, nx2 = -(-ny // s) * s, -(-nx // s) * s
    p = np.zeros((ny2, nx2))
    p[:ny, :nx] = a
    return p.reshape(ny2 // s, s, nx2 // s, s).sum(axis=(1, 3))


def mesh_edges(grid, offset, shape):
    (iy0, ix0), (ny, nx) = offset, shape
    xe = grid.x0 + grid.dx * (ix0 + np.arange(nx + 1) - 0.5)
    ye = grid.y0 + grid.dy * (iy0 + np.arange(ny + 1) - 0.5)
    return xe, ye


def extent_from_edges(xe, ye, cfg, use_config=True, zoom=1.0):
    """Map extent [x0, x1, y0, y1] in metres in the model projection: plot.map_extent_model for the monthly
    maps if given, otherwise (and always for scene figures) the occupied area, scaled by `zoom` about its
    centre (zoom > 1 shows more of the surroundings)."""
    ext = cfg["plot"].get("map_extent_model") if use_config else None
    if ext:
        return list(ext)
    cx, cy = 0.5 * (xe.min() + xe.max()), 0.5 * (ye.min() + ye.max())
    hx, hy = 0.5 * (xe.max() - xe.min()) * zoom, 0.5 * (ye.max() - ye.min()) * zoom
    return [cx - hx, cx + hx, cy - hy, cy + hy]


def nice_step(span, target=4):
    steps = np.array([0.05, 0.1, 0.2, 0.25, 0.5, 1, 2, 2.5, 5, 10, 15, 20, 30, 45, 60, 90])
    return steps[np.argmin(np.abs(np.log(steps / max(span / target, 1e-6))))]


def draw_lonlat_grid(ax, grid, extent):
    """Labelled longitude/latitude lines (contours of the lon and lat fields over the map extent)."""
    try:
        from pyproj import CRS, Transformer
        crs = CRS.from_proj4(grid.proj4)
        tr = Transformer.from_crs(crs, crs.geodetic_crs, always_xy=True)
        X, Y = np.meshgrid(np.linspace(extent[0], extent[1], 120), np.linspace(extent[2], extent[3], 120))
        lon, lat = (np.asarray(a) for a in tr.transform(X, Y))
        lon_c = lon[60, 60]
        lon = (lon - lon_c + 180.0) % 360.0 - 180.0 + lon_c            # no wrap-around inside the map
        fmts = {"lat": lambda v: f"{v:g}\u00b0N",
                "lon": lambda v: f"{abs((v + 180) % 360 - 180):g}\u00b0{'E' if (v + 180) % 360 - 180 >= 0 else 'W'}"}
        for name, field in (("lat", lat), ("lon", lon)):
            if name == "lon":
                jump = np.zeros(field.shape, dtype=bool)
                jump[:, :-1] |= np.abs(np.diff(field, axis=1)) > 90
                jump[:-1, :] |= np.abs(np.diff(field, axis=0)) > 90
                field = np.ma.masked_where(jump, field)
            lo, hi = np.nanmin(field), np.nanmax(field)
            step = nice_step(hi - lo)
            levels = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
            if len(levels) == 0:
                continue
            cs = ax.contour(X, Y, field, levels=levels, colors="0.35", linewidths=0.6, linestyles=":", zorder=3)
            ax.clabel(cs, cs.levels, inline=True, fontsize=6, fmt=fmts[name])
    except Exception as e:                                         # never let the grid break a figure
        log(f"Warning: lon/lat lines not drawn ({type(e).__name__}: {e})")


def draw_vector_panel(ax, grid, offset, cells, stride, min_count, kind, cfg):
    """Unit arrows (fixed length) on top of a map: 'bias' = direction difference model - observation
    (vertical: no difference, clockwise positive), 'model' / 'obs' = direction of the mean vector."""
    ny, nx = cells["cnt"].shape
    b = {k: block_sum(v, stride) for k, v in cells.items()}
    cnt = b["cnt"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = cnt >= min_count
        mxm, mym, mxo, myo = (b["sdXm"] / cnt, b["sdYm"] / cnt, b["sdXo"] / cnt, b["sdYo"] / cnt)
        if kind == "bias":
            ang = bearing(mxm, mym) - bearing(mxo, myo)
            u, v = np.sin(ang), np.cos(ang)
        else:
            dx, dy = (mxm, mym) if kind == "model" else (mxo, myo)
            nrm = np.hypot(dx, dy)
            u, v = dx / nrm, dy / nrm
    ok &= np.isfinite(u) & np.isfinite(v)
    jb, ib = np.meshgrid(np.arange(cnt.shape[1]), np.arange(cnt.shape[0]))
    (iy0, ix0) = offset
    xc = grid.x0 + grid.dx * (ix0 + stride * jb + (stride - 1) / 2.0)
    yc = grid.y0 + grid.dy * (iy0 + stride * ib + (stride - 1) / 2.0)
    ax.quiver(xc[ok], yc[ok], u[ok], v[ok], angles="uv", scale_units="inches", scale=5.0, pivot="mid",
              color="k", width=0.006, headwidth=4, headlength=4.5, edgecolor="w", linewidth=0.4, zorder=5)


def plot_mean_figure(cells, offset, grid, cfg, title, min_count, config_extent=True, zoom=1, totals=None, gridlines=False):
    """1x3 figure: (a) drift bias with direction-difference arrows, (b) model drift, (c) observed drift."""
    plt = get_pyplot()
    ny, nx = cells["cnt"].shape
    cnt = cells["cnt"]
    with np.errstate(invalid="ignore", divide="ignore"):
        ok = cnt >= min_count
        mod = np.where(ok, cells["sLm"] / cnt, np.nan)
        obs = np.where(ok, cells["sLo"] / cnt, np.nan)
        bias = mod - obs
    xe, ye = mesh_edges(grid, offset, (ny, nx))
    extent = extent_from_edges(xe, ye, cfg, config_extent, zoom)
    stride = int(cfg["plot"]["arrow_stride"]) or max(1, int(round(max(ny, nx) * zoom / 20.0)))      # about 20 arrows across the panel
    vmax = np.nanpercentile(np.concatenate([mod[ok], obs[ok]]), 98) if ok.any() else 1.0
    br = float(cfg["plot"]["bias_range"])

    fig = plt.figure(figsize=(19, 6.8))
    gs = fig.add_gridspec(1, 3, wspace=0.12)
    axs = [make_axes(fig, gs[0, i], grid, cfg, extent, gridlines=gridlines) for i in range(3)]
    im_b = axs[0].pcolormesh(xe, ye, bias, cmap=get_cmap_balance(), vmin=-br, vmax=br, zorder=2)
    im_m = axs[1].pcolormesh(xe, ye, mod, cmap="viridis", vmin=0, vmax=vmax, zorder=2)
    axs[2].pcolormesh(xe, ye, obs, cmap="viridis", vmin=0, vmax=vmax, zorder=2)
    for ax, kind in zip(axs, ("bias", "model", "obs")):
        draw_vector_panel(ax, grid, offset, cells, stride, min_count, kind, cfg)
    fig.colorbar(im_b, ax=axs[0], shrink=0.75, pad=0.02, label="Drift bias (model - SAR), km/day")
    fig.colorbar(im_m, ax=axs[1:], shrink=0.75, pad=0.02, label="Drift speed, km/day")
    n_shown = cnt[ok].sum()
    n_tot, mean_bias = totals if totals is not None else (
        n_shown, (cells["sLm"][ok].sum() - cells["sLo"][ok].sum()) / n_shown if n_shown else np.nan)
    shown = f" ({int(n_shown)} in the cells drawn)" if int(n_shown) != int(n_tot) else ""
    axs[0].set_title(f"{title}\nBias: arrows show model - SAR direction (up = no difference, clockwise +)\n"
                     f"count = {int(n_tot)}{shown}; mean bias = {mean_bias:.2f} km/day", fontsize=9)
    axs[1].set_title("Model drift\ncolour: speed; arrows: direction", fontsize=9)
    axs[2].set_title("SAR drift\ncolour: speed; arrows: direction", fontsize=9)
    return fig


def stats_title(label, st_all, st_hot):
    lines = []
    if st_all is not None:
        lines += [f"{label}\nCount = {st_all['count']}; bias = {st_all['bias']:.2f} km/day;",
                  f"$r^2$ = {st_all['r_squared']:.2f}; RMSE = {st_all['rmse']:.2f} km/day",
                  f"RMS TE = {st_all['traj_error']:.2f} km/day"]
    if st_hot is not None:
        share = f" ({100.0 * st_hot['count'] / st_all['count']:.0f} %)" if st_all is not None else ""
        lines += [f"[hot] Count={st_hot['count']}{share}; bias={st_hot['bias']:.2f};",
                  f"$r^2$={st_hot['r_squared']:.2f}; RMSE={st_hot['rmse']:.2f};",
                  f"RMS TE={st_hot['traj_error']:.2f} km/day"]
    return "\n".join(lines)


def plot_heatmap(summary, cfg, label):
    plt = get_pyplot()
    counts, edges = summary["hist"], summary["bin_edges"]
    total = counts.sum()
    dens = counts / (total * np.diff(edges)[0] ** 2) if total else counts
    print('496', dens.min(), {q: f"{np.percentile(dens, q):0.3e}" for q in [10,20,30,40,50,60,70,80,90]}, dens.max())
    fig, ax = plt.subplots(figsize=(7.5, 7.2))
    lim = [edges[0], edges[-1]]
    im = ax.imshow(dens, origin="lower", extent=[*lim, *lim], cmap="magma", interpolation="nearest",
                   vmin=0, vmax=np.percentile(dens[dens > 0], 99) if total else None)
    hot_on = bool(summary["attrs"]["hot_region_enabled"])
    if hot_on and total:
        hot_mask = summary["hot_region_mask"].astype(float)
        centres = 0.5 * (edges[:-1] + edges[1:])
        ax.contour(centres, centres, hot_mask, levels=[0.5], colors="cyan", linewidths=1.0)
    ax.plot(lim, lim, ":g")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("SAR drift speed, km/day")
    ax.set_ylabel("Model drift speed, km/day")
    st_all = title_stats(summary["sums_all"].sum(axis=1))
    st_hot = title_stats(summary["sums_hot"].sum(axis=1)) if hot_on else None
    ax.set_title(stats_title(f"SAR drifts: {label}", st_all, st_hot), fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Density")
    fig.tight_layout()
    return fig


def plot_polar_heatmap(summary, cfg, label):
    plt = get_pyplot()
    h = summary["polar_hist"]
    polar_th_edges = summary["polar_theta_edges"]
    polar_r_edges = summary["polar_ratio_edges"]
    dens = h / (h.sum() * np.diff(polar_th_edges)[0] * np.diff(polar_r_edges)[0]) if h.sum() else h
    fig = plt.figure(figsize=(8, 7.5))
    ax = fig.add_subplot(111, polar=True)
    dth, rr = np.meshgrid(polar_th_edges, polar_r_edges)
    im = ax.pcolormesh(dth, rr, dens.T, cmap="magma", vmin=0, vmax=np.percentile(dens, 97.5))
    ax.plot(0, 1, "+g", markersize=15)
    ax.set_theta_zero_location("N")
    ax.set_theta_direction(-1)
    ax.set_rlabel_position(22.5)
    ticks = np.linspace(0, 360, 8, endpoint=False)
    ax.set_xticks(np.deg2rad(ticks))
    ax.set_xticklabels([fr"{int(t)}$^\circ$" for t in ticks])
    ax.text(np.pi / 2, ax.get_rmax() * 1.1, "$v_m/v_o$", fontsize=12, ha="center", va="bottom")
    ax.text(-np.pi / 2, ax.get_rmax() * 1.1, r"$\theta_m - \theta_o$ (degrees, clockwise +)",
            fontsize=12, ha="center", va="top")
    st = title_stats(summary["sums_all"].sum(axis=1))
    ax.set_title(stats_title(f"SAR drifts: {label}", st, None), fontsize=9, pad=28)
    fig.colorbar(im, ax=ax, shrink=0.7, pad=0.1, label="Density")
    return fig


def plot_bias_maps(summary, cfg, label, zoom=1):
    """Mean drift bias per model grid cell for all, hot and cold points."""
    plt = get_pyplot()
    grid, c, ch = summary["grid"], summary["cells"], summary["cells_hot"]
    min_count = cfg["plot"]["min_count_month"]
    crop, offset = crop_dense(c, grid, min_count)
    if crop is None:
        return None
    # use the same crop window for the hot arrays
    iy0, ix0 = offset
    ny, nx = crop["cnt"].shape
    hot_cnt = ch["cnt"].reshape(grid.ny, grid.nx)[iy0:iy0 + ny, ix0:ix0 + nx].astype(float)
    hot_sb = ch["sbias"].reshape(grid.ny, grid.nx)[iy0:iy0 + ny, ix0:ix0 + nx].astype(float)
    all_sb = crop["sLm"] - crop["sLo"]
    # totals over ALL points of each class (not only those in the cells that are drawn)
    t_all_n, t_all_sb = c["cnt"].sum(), c["sLm"].sum() - c["sLo"].sum()
    t_hot_n, t_hot_sb = ch["cnt"].sum(), ch["sbias"].sum()
    panels = [("All", crop["cnt"], all_sb, t_all_n, t_all_sb)]
    if summary["attrs"]["hot_region_enabled"]:
        panels += [("Hot", hot_cnt, hot_sb, t_hot_n, t_hot_sb),
                   ("Cold", crop["cnt"] - hot_cnt, all_sb - hot_sb, t_all_n - t_hot_n, t_all_sb - t_hot_sb)]
    xe, ye = mesh_edges(grid, offset, (ny, nx))
    extent = extent_from_edges(xe, ye, cfg, True, zoom)
    br = float(cfg["plot"]["bias_range"])
    fig = plt.figure(figsize=(6.2 * len(panels) + 1.2, 6.8))
    gs = fig.add_gridspec(1, len(panels), wspace=0.1)
    axs = [make_axes(fig, gs[0, i], grid, cfg, extent) for i in range(len(panels))]
    im = None
    for ax, (name, cnt, sb, n_tot, sb_tot) in zip(axs, panels):
        ok = cnt >= min_count
        with np.errstate(invalid="ignore", divide="ignore"):
            bias = np.where(ok, sb / cnt, np.nan)
        im = ax.pcolormesh(xe, ye, bias, cmap=get_cmap_balance(), vmin=-br, vmax=br, zorder=2)
        n_shown = cnt[ok].sum()
        mean = sb_tot / n_tot if n_tot else np.nan
        ax.set_title(f"{name} drifts: {label}\ncount = {int(n_tot)} ({int(n_shown)} in drawn cells)\n"
                     f"mean bias = {mean:.2f} km/day", fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.75, pad=0.02, label="Drift bias (model - SAR), km/day")
    fig.text(0.5, 0.02, f"Cells with fewer than {min_count} vectors are not drawn "
                        f"(plot.min_count_month); counts and mean bias are over all points.",
             ha="center", fontsize=8, color="0.3")
    return fig


def plot_scalar_histograms(summary, cfg, label):
    plt = get_pyplot()
    labels = {s["output_name"]: s.get("label", s["output_name"]) for s in cfg["model_data"]["scalar_variable_names"]}
    items = list(summary["scalars"].items())
    if not items:
        return None
    fig, axs = plt.subplots(len(items), 2, figsize=(10, 3.2 * len(items)), squeeze=False)
    for i, (name, sc) in enumerate(items):
        e = sc["edges"]
        w = np.diff(e)
        for j, (kind, title) in enumerate((("hot", '"Hot"'), ("cold", '"Cold"'))):
            ax = axs[i, j]
            h = sc[kind]
            dens = h / (h.sum() * w) if h.sum() else h
            ax.bar(0.5 * (e[:-1] + e[1:]), dens, width=w, color="tab:blue")
            if i == 0:
                ax.set_title(f"{title} ({label})")
            if j == 0:
                ax.set_ylabel("PDF")
            xlab = labels[name] + (f", {sc['units']}" if sc["units"] != "1" else "")
            ax.set_xlabel(xlab)
    fig.tight_layout()
    return fig


def save_fig(fig, path):
    if fig is None:
        return
    log(f"Saving {path}")
    fig.savefig(path, bbox_inches="tight", dpi=110)
    get_pyplot().close(fig)


def make_monthly_plots(summary, cfg, plot_dir, stem, label, overwrite):
    pc = cfg["plot"]
    todo = []
    if pc["heatmaps"]:
        todo.append((f"heatmap_{stem}.png", lambda: plot_heatmap(summary, cfg, label)))
    if pc["direction_heatmaps"]:
        todo.append((f"heatmap_dirn_{stem}.png", lambda: plot_polar_heatmap(summary, cfg, label)))
    if pc["bias_maps"]:
        todo.append((f"bias_maps_{stem}.png", lambda: plot_bias_maps(summary, cfg, label)))
        def mean_fig():
            crop, offset = crop_dense(summary["cells"], summary["grid"], pc["min_count_month"])
            if crop is None:
                return None
            c = summary["cells"]
            n_tot = c["cnt"].sum()
            totals = (n_tot, (c["sLm"].sum() - c["sLo"].sum()) / n_tot)
            return plot_mean_figure(crop, offset, summary["grid"], cfg, f"Monthly mean: {label}",
                                    pc["min_count_month"], totals=totals)
        todo.append((f"mean_maps_{stem}.png", mean_fig))
    if pc["scalar_histograms"] and summary["attrs"]["hot_region_enabled"]:
        todo.append((f"scalar_histograms_{stem}.png", lambda: plot_scalar_histograms(summary, cfg, label)))
    for fname, make in todo:
        path = os.path.join(plot_dir, fname)
        if overwrite or not os.path.exists(path):
            save_fig(make(), path)


# ---------------------------------------------------------------------------
# Scene figures
# ---------------------------------------------------------------------------

def plot_scene(path, cfg, out_png):
    d = read_collocated(path, cfg)
    n = len(d["Lm"])
    if n == 0:
        log(f"No valid trajectories in {os.path.basename(path)}; no figure")
        return False
    grid = Grid(d["attrs"])
    uniq, sums = sparse_cell_sums(grid, d, cell_weights(d))
    crop, offset = crop_sparse(uniq, sums, grid)
    if crop is None:
        return False
    st = title_stats(point_sums(d["Lm"], d["Lo"], d["dXm"], d["dXo"], d["dYm"], d["dYo"]))
    t0 = d["attrs"]["start_time"]
    title = (f"Scene {t0} to {d['attrs']['end_time']}\ncount = {st['count']}; RMSE = {st['rmse']:.2f}; "
             f"RMS TE = {st['traj_error']:.2f} km/day")
    fig = plot_mean_figure(crop, offset, grid, cfg, title, cfg["plot"]["min_count_scene"], config_extent=False,
                           zoom=cfg["plot"]["zoom_out_scene"], gridlines=True)
    save_fig(fig, out_png)
    return True


def run_scene(task):
    cfg, path, out_png = task
    set_log_prefix("")
    return plot_scene(path, cfg, out_png)


# ---------------------------------------------------------------------------
# One calendar month = one task
# ---------------------------------------------------------------------------

def run_month(task):
    cfg, dirs, cs, ce, opts = task
    model_dir = os.path.dirname(dirs["root"])
    set_log_prefix(f"[{task_label(model_dir, cs, opts['multi'])}] " if opts["prefix"] else "")
    tm = {"pass1": 0.0, "pass2": 0.0, "write": 0.0, "plots": 0.0}
    files = find_collocated_files(dirs["coll"], cs, ce)
    if not files:
        log(f"{cs} to {ce}: no collocated files")
        return {"root": dirs["root"], "cs": cs, "path": None, "n_files": 0, "recomputed": False, "timing": tm}
    stem = f"{cs:%Y%m%d}-{ce:%Y%m%d}"
    path = os.path.join(dirs["maps"], f"summary_{stem}.nc")
    recomputed = False
    if opts["overwrite"] or not summary_is_current(path, files, cfg):
        log(f"{cs} to {ce}: summarising {len(files)} scenes")
        summary = build_summary(files, cs, ce, cfg)
        t = time.perf_counter()
        write_summary(path, summary, cs, ce, cfg, len(files))
        tm.update(pass1=summary["t_pass1"], pass2=summary["t_pass2"], write=time.perf_counter() - t)
        recomputed = True
    if not opts["no_plots"]:
        t = time.perf_counter()
        summary = load_summary(path, cfg)
        label = f"{cs:%b %Y}" if (cs.day == 1 and (ce + dt.timedelta(days=1)).day == 1) else f"{cs} to {ce}"
        make_monthly_plots(summary, cfg, dirs["maps"], stem, label, True)      # cheap, and depends on the plot settings
        tm["plots"] = time.perf_counter() - t
    return {"root": dirs["root"], "cs": cs, "path": path, "n_files": len(files), "recomputed": recomputed,
            "timing": tm}


def run_parallel(func, tasks, n_workers):
    results = []
    if n_workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=n_workers, mp_context=mp.get_context("spawn")) as ex:
            futures = [ex.submit(func, t) for t in tasks]
            try:
                for fut in as_completed(futures):
                    results.append(fut.result())
            except BaseException:
                for fut in futures:
                    fut.cancel()
                raise
    else:
        results = [func(t) for t in tasks]
    return results


def main():
    ap = make_parser("Monthly summaries, heatmaps and maps of collocated model and SAR drift.")
    ap.add_argument("--no-plots", action="store_true", help="only write the monthly summary files")
    ap.add_argument("--timing", action="store_true", help="print a timing summary") # TODO put always on
    args = ap.parse_args()
    check_args(ap, args)
    cfg = load_config(args.config)
    all_dirs = {d: output_dirs(cfg, d) for d in args.model_data_dirs}

    chunks = month_chunks(args.start_date, args.end_date)
    jobs_dirs = [(d, cs, ce) for d in args.model_data_dirs for cs, ce in chunks]
    n_workers = min(args.workers, len(jobs_dirs))
    multi = len(args.model_data_dirs) > 1
    opts = {"overwrite": args.overwrite, "no_plots": args.no_plots, "prefix": n_workers > 1 or multi, "multi": multi}
    print(f"{len(args.model_data_dirs)} model director{'ies' if multi else 'y'}, {len(chunks)} month(s), "
          f"{n_workers} worker(s)")
    t_wall = time.perf_counter()
    results = run_parallel(run_month, [(cfg, all_dirs[d], cs, ce, opts) for d, cs, ce in jobs_dirs], n_workers)
    t_wall = time.perf_counter() - t_wall
    for d in args.model_data_dirs:
        rs = [r for r in results if r["root"] == all_dirs[d]["root"]]
        print(f"{d}: {sum(r['recomputed'] for r in rs)} monthly summaries (re)computed, "
              f"{sum(r['n_files'] for r in rs)} scenes in the period; output in {all_dirs[d]['maps']}")
    if args.timing:
        tot = {k: sum(r["timing"][k] for r in results) for k in ("pass1", "pass2", "write", "plots")}
        print(f"\nTiming (summed over workers; wall time {t_wall:.1f} s with {n_workers} worker(s)): "
              f"pass 1 {tot['pass1']:.1f} s, pass 2 {tot['pass2']:.1f} s, writing summaries {tot['write']:.1f} s, "
              f"monthly figures {tot['plots']:.1f} s")

    if cfg["plot"]["scene_plots"] and not args.no_plots:
        tasks = []
        for d in args.model_data_dirs:
            scene_dir = os.path.join(all_dirs[d]["maps"], "scenes")
            os.makedirs(scene_dir, exist_ok=True)
            for f in find_collocated_files(all_dirs[d]["coll"], args.start_date, args.end_date):
                png = os.path.join(scene_dir, os.path.basename(f).replace("_eval.nc", ".png"))
                if args.overwrite or not os.path.exists(png):
                    tasks.append((cfg, f, png))
        print(f"{len(tasks)} scene figures to make")
        t = time.perf_counter()
        n = run_parallel(run_scene, tasks, min(args.workers, max(len(tasks), 1)))
        print(f"{sum(bool(x) for x in n)} scene figures made in {time.perf_counter() - t:.1f} s")


if __name__ == "__main__":
    main()
