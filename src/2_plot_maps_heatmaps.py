#!/usr/bin/env python3
"""
Monthly summaries, heatmaps and maps of the collocated model/SAR drift, and optional scene figures.

Usage:
  python 2_plot_maps_heat_maps.py CONFIG.toml MODEL_DATA_DIR START_DATE END_DATE
                                  [--workers N] [--overwrite] [--scenes] [--no-plots]

The period is split into calendar months. For each month the collocated files of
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
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

import numpy as np
from netCDF4 import Dataset, date2num

from sidrift_common import (SUM_NAMES, Grid, bearing, bin_edges, check_args, find_collocated_files, hot_mask,
                            hot_threshold, load_config, log, make_parser, month_chunks, output_dirs,
                            parse_file_times, point_sums, read_collocated, read_var, scalar_names,
                            set_log_prefix, title_stats)

POLAR_R_EDGES = np.linspace(0.01, 2, 100)
POLAR_TH_EDGES = np.linspace(0, 2 * np.pi, 300)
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
    nb = len(edges) - 1
    days = [cs + dt.timedelta(days=k) for k in range((ce - cs).days + 1)]
    day_index = {d: i for i, d in enumerate(days)}
    names = scalar_names(cfg)
    hot_on = bool(cfg["hot_region"]["enabled"])

    S = {"hist": np.zeros((nb, nb)), "polar": np.zeros((len(POLAR_TH_EDGES) - 1, len(POLAR_R_EDGES) - 1)),
         "sums_all": np.zeros((len(SUM_NAMES), len(days))), "sums_hot": np.zeros((len(SUM_NAMES), len(days))),
         "n_all": 0, "n_valid": 0, "grid": None, "cells": {}, "cells_hot": {}, "units": {}, "attrs": {},
         "smin": {n: np.inf for n in names}, "smax": {n: -np.inf for n in names}}

    # ---- pass 1
    for f in files:
        d = read_collocated(f, cfg)
        S["n_all"] += d["n_all"]
        n = len(d["Lm"])
        if S["grid"] is None:
            S["grid"] = Grid(d["attrs"])
            S["units"] = d["units"]
            S["attrs"] = {k: d["attrs"][k] for k in ("proj4_string", "grid_x0", "grid_y0", "grid_dx", "grid_dy",
                                                    "grid_nx", "grid_ny")}
            size = S["grid"].nx * S["grid"].ny
            S["cells"] = {k: np.zeros(size) for k in CELL_NAMES}
            S["cells_hot"] = {k: np.zeros(size) for k in ("cnt", "sbias")}
        if n == 0:
            continue
        S["n_valid"] += n
        i_day = day_index[parse_file_times(f)[0].date()]
        S["hist"] += np.histogram2d(d["Lm"], d["Lo"], bins=[edges, edges])[0]
        sel = d["Lo"] > 0.01
        ratio = d["Lm"][sel] / d["Lo"][sel]
        dth = np.mod(bearing(d["dXm"][sel], d["dYm"][sel]) - bearing(d["dXo"][sel], d["dYo"][sel]), 2 * np.pi)
        S["polar"] += np.histogram2d(dth, ratio, bins=[POLAR_TH_EDGES, POLAR_R_EDGES])[0]
        S["sums_all"][:, i_day] += point_sums(d["Lm"], d["Lo"], d["dXm"], d["dXo"], d["dYm"], d["dYo"])
        uniq, sums = sparse_cell_sums(S["grid"], d, cell_weights(d))
        for k in CELL_NAMES:
            S["cells"][k][uniq] += sums[k]
        for nme in names:
            S["smin"][nme] = min(S["smin"][nme], np.nanmin(d[nme])) if np.isfinite(d[nme]).any() else S["smin"][nme]
            S["smax"][nme] = max(S["smax"][nme], np.nanmax(d[nme])) if np.isfinite(d[nme]).any() else S["smax"][nme]

    S["threshold"] = hot_threshold(S["hist"], cfg["hot_region"]["percentile"]) if hot_on else np.nan
    S["sc_edges"] = {n: (np.linspace(S["smin"][n], S["smax"][n], N_SCALAR_BINS + 1)
                         if np.isfinite(S["smin"][n]) and S["smax"][n] > S["smin"][n] else None) for n in names}
    S["sc_hot"] = {n: np.zeros(N_SCALAR_BINS) for n in names}
    S["sc_cold"] = {n: np.zeros(N_SCALAR_BINS) for n in names}

    # ---- pass 2: hot region
    if hot_on and S["n_valid"] > 0:
        for f in files:
            d = read_collocated(f, cfg)
            if len(d["Lm"]) == 0:
                continue
            hm = hot_mask(d["Lm"], d["Lo"], S["hist"], S["threshold"], edges)
            i_day = day_index[parse_file_times(f)[0].date()]
            if hm.any():
                S["sums_hot"][:, i_day] += point_sums(d["Lm"][hm], d["Lo"][hm], d["dXm"][hm], d["dXo"][hm],
                                                     d["dYm"][hm], d["dYo"][hm])
                dh = {k: v[hm] for k, v in d.items() if isinstance(v, np.ndarray)}
                uniq, sums = sparse_cell_sums(S["grid"], dh, {"cnt": np.ones_like(dh["Lm"]),
                                                              "sbias": dh["Lm"] - dh["Lo"]})
                for k in ("cnt", "sbias"):
                    S["cells_hot"][k][uniq] += sums[k]
            for nme in names:
                e = S["sc_edges"][nme]
                if e is None:
                    continue
                S["sc_hot"][nme] += np.histogram(d[nme][hm], bins=e)[0]
                S["sc_cold"][nme] += np.histogram(d[nme][~hm], bins=e)[0]
    return S


def write_summary(path, S, cs, ce, cfg, n_files):
    time_units = cfg["output"]["time_units"]
    days = [cs + dt.timedelta(days=k) for k in range((ce - cs).days + 1)]
    g = S["grid"]
    tmp = path + ".tmp"
    try:
        with Dataset(tmp, "w") as ds:
            ds.title = "Monthly summary of collocated model and SAR drift"
            ds.first_date, ds.last_date = cs.isoformat(), ce.isoformat()
            ds.n_files, ds.n_trajectories, ds.n_valid = n_files, S["n_all"], S["n_valid"]
            ds.hot_region_enabled = int(bool(cfg["hot_region"]["enabled"]))
            ds.hot_region_percentile = float(cfg["hot_region"]["percentile"])
            ds.hot_region_threshold_count = float(S["threshold"])
            ds.sic_threshold = float(cfg["filters"]["sic_threshold"])
            ds.max_velocity = float(cfg["filters"]["max_velocity"])
            ds.sum_names = ",".join(SUM_NAMES)
            for k, v in S["attrs"].items():
                ds.setncattr(k, v)
            nb = S["hist"].shape[0]
            for name, size in (("bin_mod", nb), ("bin_obs", nb), ("bin_edge", nb + 1), ("day", len(days)),
                               ("sum", len(SUM_NAMES)), ("theta", len(POLAR_TH_EDGES) - 1),
                               ("ratio", len(POLAR_R_EDGES) - 1), ("theta_edge", len(POLAR_TH_EDGES)),
                               ("ratio_edge", len(POLAR_R_EDGES)), ("y", g.ny), ("x", g.nx),
                               ("sbin", N_SCALAR_BINS), ("sbin_edge", N_SCALAR_BINS + 1)):
                ds.createDimension(name, size)

            def put(name, dims, data, dtype="f8", **attrs):
                v = ds.createVariable(name, dtype, dims, zlib=True, complevel=4)
                v[:] = data
                for k, a in attrs.items():
                    v.setncattr(k, a)

            put("time", ("day",), [date2num(dt.datetime(d.year, d.month, d.day), time_units) for d in days],
                units=time_units)
            put("bin_edges", ("bin_edge",), bin_edges(cfg), units="km/day")
            put("hist", ("bin_mod", "bin_obs"), S["hist"], description="counts; rows: model speed, columns: observed speed")
            put("polar_hist", ("theta", "ratio"), S["polar"])
            put("polar_theta_edges", ("theta_edge",), POLAR_TH_EDGES)
            put("polar_ratio_edges", ("ratio_edge",), POLAR_R_EDGES)
            put("sums_all", ("sum", "day"), S["sums_all"])
            put("sums_hot", ("sum", "day"), S["sums_hot"])
            for k, a in S["cells"].items():
                put(f"cell_{k}", ("y", "x"), a.reshape(g.ny, g.nx), dtype="f4")
            for k, a in S["cells_hot"].items():
                put(f"cell_hot_{k}", ("y", "x"), a.reshape(g.ny, g.nx), dtype="f4")
            for n, e in S["sc_edges"].items():
                if e is not None:
                    put(f"scalar_{n}_edges", ("sbin_edge",), e, units=S["units"].get(n, "1"))
                    put(f"scalar_{n}_hot", ("sbin",), S["sc_hot"][n])
                    put(f"scalar_{n}_cold", ("sbin",), S["sc_cold"][n])
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def load_summary(path, cfg):
    S = {}
    with Dataset(path) as ds:
        S["attrs"] = {k: ds.getncattr(k) for k in ds.ncattrs()}
        for k in ("hist", "polar_hist", "sums_all", "sums_hot", "bin_edges", "time"):
            S[k] = read_var(ds, k)
        S["cells"] = {k: read_var(ds, f"cell_{k}") for k in CELL_NAMES}
        S["cells_hot"] = {k: read_var(ds, f"cell_hot_{k}") for k in ("cnt", "sbias")}
        S["scalars"] = {}
        for n in scalar_names(cfg):
            if f"scalar_{n}_edges" in ds.variables:
                S["scalars"][n] = {"edges": read_var(ds, f"scalar_{n}_edges"), "hot": read_var(ds, f"scalar_{n}_hot"),
                                   "cold": read_var(ds, f"scalar_{n}_cold"),
                                   "units": getattr(ds.variables[f"scalar_{n}_edges"], "units", "1")}
    S["grid"] = Grid(S["attrs"])
    return S


def summary_is_current(path, files):
    if not os.path.exists(path):
        return False
    try:
        with Dataset(path) as ds:
            if int(ds.n_files) != len(files):
                return False
    except Exception:
        return False
    return os.path.getmtime(path) >= max(os.path.getmtime(f) for f in files)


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


def make_axes(fig, spec, grid, cfg, extent):
    """Axes in the model projection (a cartopy map if available) with extent [x0, x1, y0, y1] in metres."""
    crs = cartopy_crs(grid.proj4)
    if crs is not None:
        ax = fig.add_subplot(spec, projection=crs)
        ax.set_extent(extent, crs=crs)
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


def extent_from_edges(xe, ye, cfg):
    ext = cfg["plot"].get("map_extent")          # optional [x0, x1, y0, y1] in the model projection (m)
    return list(ext) if ext else [xe.min(), xe.max(), ye.min(), ye.max()]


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
    ax.quiver(xc[ok], yc[ok], u[ok], v[ok], angles="uv", scale_units="inches", scale=4.0, pivot="mid",
              color="k", width=0.006, headwidth=4, headlength=4.5, edgecolor="w", linewidth=0.4, zorder=5)


def plot_mean_figure(cells, offset, grid, cfg, title, min_count):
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
    extent = extent_from_edges(xe, ye, cfg)
    stride = int(cfg["plot"]["arrow_stride"]) or max(1, int(round(max(ny, nx) / 16.0)))      # about 16 arrows across
    vmax = np.nanpercentile(np.concatenate([mod[ok], obs[ok]]), 98) if ok.any() else 1.0
    br = float(cfg["plot"]["bias_range"])

    fig = plt.figure(figsize=(19, 6.8))
    gs = fig.add_gridspec(1, 3, wspace=0.12)
    axs = [make_axes(fig, gs[0, i], grid, cfg, extent) for i in range(3)]
    im_b = axs[0].pcolormesh(xe, ye, bias, cmap=get_cmap_balance(), vmin=-br, vmax=br, zorder=2)
    im_m = axs[1].pcolormesh(xe, ye, mod, cmap="viridis", vmin=0, vmax=vmax, zorder=2)
    axs[2].pcolormesh(xe, ye, obs, cmap="viridis", vmin=0, vmax=vmax, zorder=2)
    for ax, kind in zip(axs, ("bias", "model", "obs")):
        draw_vector_panel(ax, grid, offset, cells, stride, min_count, kind, cfg)
    fig.colorbar(im_b, ax=axs[0], shrink=0.75, pad=0.02, label="Drift bias (model - SAR), km/day")
    fig.colorbar(im_m, ax=axs[1:], shrink=0.75, pad=0.02, label="Drift speed, km/day")
    n = cnt[ok].sum()
    mean_bias = (cells["sLm"][ok].sum() - cells["sLo"][ok].sum()) / n if n else np.nan
    axs[0].set_title(f"{title}\nBias: arrows show model - SAR direction (up = no difference, clockwise +)\n"
                     f"count = {int(n)}; mean bias = {mean_bias:.2f} km/day", fontsize=9)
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
        lines += [f"[hot] Count={st_hot['count']}; bias={st_hot['bias']:.2f};",
                  f"$r^2$={st_hot['r_squared']:.2f}; RMSE={st_hot['rmse']:.2f};",
                  f"RMS TE={st_hot['traj_error']:.2f} km/day"]
    return "\n".join(lines)


def plot_heatmap(S, cfg, label):
    plt = get_pyplot()
    counts, edges = S["hist"], S["bin_edges"]
    total = counts.sum()
    dens = counts / (total * np.diff(edges)[0] ** 2) if total else counts
    fig, ax = plt.subplots(figsize=(7.5, 7.2))
    lim = [edges[0], edges[-1]]
    im = ax.imshow(dens, origin="lower", extent=[*lim, *lim], cmap="magma", interpolation="nearest",
                   vmin=0, vmax=np.percentile(dens, 97.5))
    hot_on = bool(S["attrs"]["hot_region_enabled"])
    if hot_on and total:
        thr = S["attrs"]["hot_region_threshold_count"] / (total * np.diff(edges)[0] ** 2)
        centres = 0.5 * (edges[:-1] + edges[1:])
        ax.contour(centres, centres, dens, levels=[thr], colors="cyan", linewidths=1.0)
    ax.plot(lim, lim, ":g")
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_xlabel("SAR drift speed, km/day")
    ax.set_ylabel("Model drift speed, km/day")
    st_all = title_stats(S["sums_all"].sum(axis=1))
    st_hot = title_stats(S["sums_hot"].sum(axis=1)) if hot_on else None
    ax.set_title(stats_title(f"SAR drifts: {label}", st_all, st_hot), fontsize=9)
    fig.colorbar(im, ax=ax, shrink=0.8, label="Density")
    fig.tight_layout()
    return fig


def plot_polar_heatmap(S, cfg, label):
    plt = get_pyplot()
    h = S["polar_hist"]
    dens = h / (h.sum() * np.diff(POLAR_TH_EDGES)[0] * np.diff(POLAR_R_EDGES)[0]) if h.sum() else h
    fig = plt.figure(figsize=(8, 7.5))
    ax = fig.add_subplot(111, polar=True)
    dth, rr = np.meshgrid(POLAR_TH_EDGES, POLAR_R_EDGES)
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
    st = title_stats(S["sums_all"].sum(axis=1))
    ax.set_title(stats_title(f"SAR drifts: {label}", st, None), fontsize=9, pad=28)
    fig.colorbar(im, ax=ax, shrink=0.7, pad=0.1, label="Density")
    return fig


def plot_bias_maps(S, cfg, label):
    """Mean drift bias per model grid cell for all, hot and cold points."""
    plt = get_pyplot()
    grid, c, ch = S["grid"], S["cells"], S["cells_hot"]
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
    panels = [("All", crop["cnt"], all_sb)]
    if S["attrs"]["hot_region_enabled"]:
        panels += [("Hot", hot_cnt, hot_sb), ("Cold", crop["cnt"] - hot_cnt, all_sb - hot_sb)]
    xe, ye = mesh_edges(grid, offset, (ny, nx))
    extent = extent_from_edges(xe, ye, cfg)
    br = float(cfg["plot"]["bias_range"])
    fig = plt.figure(figsize=(6.2 * len(panels) + 1.2, 6.8))
    gs = fig.add_gridspec(1, len(panels), wspace=0.1)
    axs = [make_axes(fig, gs[0, i], grid, cfg, extent) for i in range(len(panels))]
    im = None
    for ax, (name, cnt, sb) in zip(axs, panels):
        ok = cnt >= min_count
        with np.errstate(invalid="ignore", divide="ignore"):
            bias = np.where(ok, sb / cnt, np.nan)
        im = ax.pcolormesh(xe, ye, bias, cmap=get_cmap_balance(), vmin=-br, vmax=br, zorder=2)
        n = cnt[ok].sum()
        ax.set_title(f"{name} drifts: {label}\ncount = {int(n)}; mean bias = "
                     f"{(sb[ok].sum() / n if n else np.nan):.2f} km/day", fontsize=9)
    fig.colorbar(im, ax=axs, shrink=0.75, pad=0.02, label="Drift bias (model - SAR), km/day")
    return fig


def plot_scalar_histograms(S, cfg, label):
    plt = get_pyplot()
    labels = {s["output_name"]: s.get("label", s["output_name"]) for s in cfg["model_data"]["scalar_variable_names"]}
    items = list(S["scalars"].items())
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


def make_monthly_plots(S, cfg, plot_dir, stem, label, overwrite):
    pc = cfg["plot"]
    todo = []
    if pc["heatmaps"]:
        todo.append((f"heatmap_{stem}.png", lambda: plot_heatmap(S, cfg, label)))
    if pc["direction_heatmaps"]:
        todo.append((f"heatmap_dirn_{stem}.png", lambda: plot_polar_heatmap(S, cfg, label)))
    if pc["bias_maps"]:
        todo.append((f"bias_maps_{stem}.png", lambda: plot_bias_maps(S, cfg, label)))
        def mean_fig():
            crop, offset = crop_dense(S["cells"], S["grid"], pc["min_count_month"])
            return None if crop is None else plot_mean_figure(crop, offset, S["grid"], cfg, f"Monthly mean: {label}",
                                                              pc["min_count_month"])
        todo.append((f"mean_maps_{stem}.png", mean_fig))
    if pc["scalar_histograms"] and S["attrs"]["hot_region_enabled"]:
        todo.append((f"scalar_histograms_{stem}.png", lambda: plot_scalar_histograms(S, cfg, label)))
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
    fig = plot_mean_figure(crop, offset, grid, cfg, title, cfg["plot"]["min_count_scene"])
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
    set_log_prefix(f"[{cs:%Y-%m}] " if opts["prefix"] else "")
    files = find_collocated_files(dirs["coll"], cs, ce)
    if not files:
        log(f"{cs} to {ce}: no collocated files")
        return {"cs": cs, "path": None, "n_files": 0, "recomputed": False}
    stem = f"{cs:%Y%m%d}-{ce:%Y%m%d}"
    path = os.path.join(dirs["maps"], f"summary_{stem}.nc")
    recomputed = False
    if opts["overwrite"] or not summary_is_current(path, files):
        log(f"{cs} to {ce}: summarising {len(files)} scenes")
        S = build_summary(files, cs, ce, cfg)
        write_summary(path, S, cs, ce, cfg, len(files))
        recomputed = True
    if not opts["no_plots"]:
        S = load_summary(path, cfg)
        label = f"{cs:%b %Y}" if (cs.day == 1 and (ce + dt.timedelta(days=1)).day == 1) else f"{cs} to {ce}"
        make_monthly_plots(S, cfg, dirs["maps"], stem, label, opts["overwrite"] or recomputed)
    return {"cs": cs, "path": path, "n_files": len(files), "recomputed": recomputed}


def run_parallel(func, tasks, n_workers, key=None):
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
    ap.add_argument("--scenes", action="store_true", help="also make one figure per scene")
    ap.add_argument("--no-plots", action="store_true", help="only write the monthly summary files")
    args = ap.parse_args()
    check_args(ap, args)
    cfg = load_config(args.config)
    dirs = output_dirs(cfg, args.model_data_dir)

    chunks = month_chunks(args.start_date, args.end_date)
    n_workers = min(args.workers, len(chunks))
    opts = {"overwrite": args.overwrite, "no_plots": args.no_plots, "prefix": n_workers > 1}
    print(f"{len(chunks)} month(s), {n_workers} worker(s)")
    results = run_parallel(run_month, [(cfg, dirs, cs, ce, opts) for cs, ce in chunks], n_workers)
    print(f"{sum(r['recomputed'] for r in results)} monthly summaries (re)computed, "
          f"{sum(r['n_files'] for r in results)} scenes in the period; output in {dirs['maps']}")

    if (args.scenes or cfg["plot"]["scene_plots"]) and not args.no_plots:
        scene_dir = os.path.join(dirs["maps"], "scenes")
        os.makedirs(scene_dir, exist_ok=True)
        tasks = []
        for f in find_collocated_files(dirs["coll"], args.start_date, args.end_date):
            png = os.path.join(scene_dir, os.path.basename(f).replace("_eval.nc", ".png"))
            if args.overwrite or not os.path.exists(png):
                tasks.append((cfg, f, png))
        print(f"{len(tasks)} scene figures to make")
        n = run_parallel(run_scene, tasks, min(args.workers, max(len(tasks), 1)))
        print(f"{sum(bool(x) for x in n)} scene figures made in {scene_dir}")


if __name__ == "__main__":
    main()
