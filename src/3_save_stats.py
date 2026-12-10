#!/usr/bin/env python3
"""
Error statistics time series of the model drift against SAR drift, with and without the hot-region filter.

Usage:
  python 3_save_stats.py CONFIG.toml START_DATE END_DATE MODEL_DATA_DIR [MODEL_DATA_DIR ...]

Reads the monthly summary files of 2_plot_maps_heat_maps.py (<subdir>/2_maps_heatmaps/summary_*.nc), which hold
the additive error sums per day, so no trajectories are loaded. The days are grouped into intervals
(time_series.group_by_month, or time_series.grouping_interval_days; 1 = daily) and the same statistics as in
the IABP comparison are computed for each interval:

  rms_drift_mod, rms_drift_obs, rms_drift_uncert_obs, bias_/std_diff_/rmse_ of drift, dX and dY,
  trajectory_error, trajectory_count

Output, in <subdir>/3_time_series/:
  eval_cmems_sar_drift_<start>-<end>_errors.nc               all valid trajectories
  eval_cmems_sar_drift_hot_region_<start>-<end>_errors.nc    trajectories in the hot region only
  eval_cmems_sar_drift_overview_<start>-<end>.png, eval_cmems_sar_drift_comparison_<start>-<end>.png

Requires: numpy, netCDF4, matplotlib
"""
import datetime as dt
import os

import numpy as np
from netCDF4 import Dataset, date2num, num2date

from sidrift_common import (ERROR_VARS, FILE_PREFIX, SUM_NAMES, check_args, load_config, log, make_parser,
                            month_chunks, output_dirs, stats_from_sums)


def load_daily_sums(maps_dir, start, end, cfg):
    """Daily error sums (len(SUM_NAMES), n_days) for all and for hot-region trajectories, start..end."""
    n = (end - start).days + 1
    sums = {"all": np.zeros((len(SUM_NAMES), n)), "hot": np.zeros((len(SUM_NAMES), n))}
    found, missing, hot_enabled, percentiles = 0, [], False, set()
    for cs, ce in month_chunks(start, end):
        path = os.path.join(maps_dir, f"summary_{cs:%Y%m%d}-{ce:%Y%m%d}.nc")
        if not os.path.exists(path):
            missing.append(f"{cs} to {ce}")
            continue
        with Dataset(path) as ds:
            lo = (cs - start).days
            k = (ce - cs).days + 1
            if ds["sums_all"].shape[1] != k:
                log(f"Warning: {path} does not cover {cs} to {ce}; ignored")
                continue
            sums["all"][:, lo:lo + k] = ds["sums_all"][:]
            sums["hot"][:, lo:lo + k] = ds["sums_hot"][:]
            if int(ds.hot_region_enabled):
                hot_enabled = True
                percentiles.add(float(ds.hot_region_percentile))
        found += 1
    if missing:
        log(f"No summary file for: {', '.join(missing)} (run 2_plot_maps_heat_maps.py for these months)")
    if percentiles and percentiles != {float(cfg["hot_region"]["percentile"])}:
        log(f"Warning: the summaries were made with hot_region.percentile = {sorted(percentiles)}, but the "
            f"configuration says {cfg['hot_region']['percentile']}; rerun 2_plot_maps_heat_maps.py")
    return sums, found, hot_enabled, sorted(percentiles)


def make_intervals(start, end, group_by_month, interval_days):
    """List of (first date, end date exclusive) covering start..end."""
    last = end + dt.timedelta(days=1)
    if group_by_month:
        return [(cs, ce + dt.timedelta(days=1)) for cs, ce in month_chunks(start, end)]
    step = dt.timedelta(days=int(interval_days))
    out, d = [], start
    while d <= end:
        out.append((d, min(d + step, last)))
        d += step
    return out


def interval_stats(day_sums, intervals, start):
    """Error statistics for each interval from the daily sums."""
    per = np.array([day_sums[:, (a - start).days:(b - start).days].sum(axis=1) for a, b in intervals]).T
    return stats_from_sums(per)


def write_series(path, intervals, stats, cfg, model_dir, hot_percentile=None):
    time_units = cfg["output"]["time_units"]
    midnight = lambda d: dt.datetime(d.year, d.month, d.day)
    t = [date2num(midnight(a) + (midnight(b) - midnight(a)) / 2, time_units) for a, b in intervals]
    bnds = [[date2num(midnight(a), time_units), date2num(midnight(b), time_units)] for a, b in intervals]
    tmp = path + ".tmp"
    try:
        with Dataset(tmp, "w") as ds:
            ds.title = "Sea-ice drift errors, model vs. SAR-based observations"
            ds.evaluation_source = "SAR (CMEMS DTU gridded drift)"
            ds.evaluation_variable = "drift"
            ds.model_results_dir = model_dir
            ds.sic_threshold = float(cfg["filters"]["sic_threshold"])
            ds.max_velocity = f"{cfg['filters']['max_velocity']} km/day"
            if hot_percentile is not None:
                ds.hot_region_percentile = float(hot_percentile)
            ds.comment = ("Drifts are standardised to 24 h. Trajectories are attributed to the date of their start; "
                          "only trajectories with valid observed and modelled drift that pass the filters are used.")
            ds.createDimension("time", len(intervals))
            ds.createDimension("nv", 2)
            tv = ds.createVariable("time", "f8", ("time",))
            tv.units, tv.calendar, tv.bounds, tv.standard_name = time_units, "standard", "time_bnds", "time"
            tv[:] = t
            bv = ds.createVariable("time_bnds", "f8", ("time", "nv"))
            bv.units = time_units
            bv[:] = bnds
            for name, descr in ERROR_VARS.items():
                if name == "trajectory_count":
                    v = ds.createVariable(name, "i4", ("time",))
                    v[:] = np.asarray(stats[name]).astype(int)
                    v.units = "1"
                else:
                    v = ds.createVariable(name, "f8", ("time",), fill_value=np.nan)
                    v[:] = stats[name]
                    v.units = "km/day"
                v.description = descr
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.remove(tmp)
        raise


def read_series(path):
    with Dataset(path) as ds:
        out = {n: np.ma.filled(ds[n][:].astype(float), np.nan) for n in ERROR_VARS}
        t = ds["time"]
        out["dates"] = np.array(num2date(t[:], t.units, only_use_cftime_datetimes=False,
                                         only_use_python_datetimes=True))
        out["units"] = ds["bias_drift"].units
    return out


# ---------------------------------------------------------------------------
# Plots (as in the IABP time series script)
# ---------------------------------------------------------------------------

def get_pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_overview(ds, min_count):
    plt = get_pyplot()
    gpi = ds["trajectory_count"] > min_count
    m = lambda a: np.where(gpi, a, np.nan)
    t, units = ds["dates"], ds["units"]
    fig, axs = plt.subplots(3, 1, sharex=True, figsize=(16, 11))
    axs[0].plot(t, m(ds["rms_drift_obs"]), "tab:blue", label="SAR")
    axs[0].plot(t, m(ds["rms_drift_mod"]), "tab:orange", label="Model")
    axs[0].set_ylabel(f"RMS drift, {units}")
    axs[0].grid(linestyle=":")
    axs[0].legend()

    axs[1].plot(t, m(ds["bias_drift"]), "tab:blue", label="Bias")
    axs[1].plot(t, m(ds["rmse_drift"]), "tab:orange", label="RMSE")
    axs[1].plot(t, m(ds["trajectory_error"]), "tab:red", label="Trajectory error")
    err = m(np.sqrt(2) * ds["rms_drift_uncert_obs"])
    axs[1].fill_between(t, -err, err, facecolor=3 * [.8], label="Obs. uncert.")
    axs[1].set_ylabel(f"Drift errors, {units}")
    axs[1].grid(linestyle=":")
    axs[1].legend()

    axs[2].plot(t, ds["trajectory_count"], "tab:blue")
    axs[2].grid(linestyle=":")
    axs[2].set_ylabel("Trajectory count")
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def plot_comparison(ds, ds_hot, min_count):
    """All vs hot-region statistics on the same axes."""
    plt = get_pyplot()
    gpi, gpi_hot = ds["trajectory_count"] > min_count, ds_hot["trajectory_count"] > min_count
    m = lambda d, g, k: np.where(g, d[k], np.nan)
    t, th, units = ds["dates"], ds_hot["dates"], ds["units"]
    kw_full = dict(color="k", linewidth=1.5)
    kw_hot = dict(color="orangered", linewidth=1.5, linestyle="--")
    fig, axs = plt.subplots(4, 1, sharex=True, figsize=(16, 15))
    err = m(ds, gpi, "rms_drift_uncert_obs") * np.sqrt(2)

    ax = axs[0]
    ax.plot(t, m(ds, gpi, "rms_drift_obs"), "-", color="steelblue", label="Obs (SAR)")
    ax.plot(th, m(ds_hot, gpi_hot, "rms_drift_obs"), "--", color="steelblue", label="Obs (SAR) (hot region)")
    ax.plot(t, m(ds, gpi, "rms_drift_mod"), label="Model (all)", **kw_full)
    ax.plot(th, m(ds_hot, gpi_hot, "rms_drift_mod"), label="Model (hot region)", **kw_hot)
    ax.set_ylabel(f"RMS drift, {units}")

    ax = axs[1]
    ax.axhline(0, color="gray", linewidth=0.8, linestyle=":")
    ax.plot(t, m(ds, gpi, "bias_drift"), label="All", **kw_full)
    ax.plot(th, m(ds_hot, gpi_hot, "bias_drift"), label="Hot region", **kw_hot)
    ax.fill_between(t, -err, err, facecolor=3 * [.8], alpha=.5, label="Obs. uncert.")
    ax.set_ylabel(f"Bias, {units}")

    for ax, key, label in ((axs[2], "rmse_drift", "RMSE"), (axs[3], "trajectory_error", "Trajectory error")):
        ax.plot(t, m(ds, gpi, key), label="All", **kw_full)
        ax.plot(th, m(ds_hot, gpi_hot, key), label="Hot region", **kw_hot)
        ax.fill_between(t, 0, err, facecolor=3 * [.8], alpha=.5, label="Obs. uncert.")
        ax.set_ylabel(f"{label}, {units}")
    for ax in axs:
        ax.grid(linestyle=":")
        ax.legend()
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def save_fig(fig, path):
    log(f"Saving {path}")
    fig.savefig(path, bbox_inches="tight", dpi=110)
    get_pyplot().close(fig)


def run(config, start_date, end_date, model_data_dirs):
    cfg = load_config(config)
    ts = cfg["time_series"]
    min_count = ts["min_count"]
    tag = f"{start_date:%Y%m%d}-{end_date:%Y%m%d}"
    intervals = make_intervals(start_date, end_date, ts["group_by_month"], ts["grouping_interval_days"])

    for model_dir in model_data_dirs:
        dirs = output_dirs(cfg, model_dir)
        print(f"{model_dir}")
        sums, found, hot_enabled, percentiles = load_daily_sums(dirs["maps"], start_date, end_date, cfg)
        if found == 0:
            log("  no summary files found; run 2_plot_maps_heat_maps.py first")
            continue
        stats = interval_stats(sums["all"], intervals, start_date)
        path = os.path.join(dirs["series"], f"{FILE_PREFIX}_{tag}_errors.nc")
        write_series(path, intervals, stats, cfg, model_dir)
        print(f"  saved {path}")
        save_fig(plot_overview(read_series(path), min_count), os.path.join(dirs["series"], f"{FILE_PREFIX}_overview_{tag}.png"))

        if cfg["hot_region"]["enabled"] and hot_enabled:
            stats_hot = interval_stats(sums["hot"], intervals, start_date)
            path_hot = os.path.join(dirs["series"], f"{FILE_PREFIX}_hot_region_{tag}_errors.nc")
            write_series(path_hot, intervals, stats_hot, cfg, model_dir, hot_percentile=percentiles[0])
            print(f"  saved {path_hot}")
            save_fig(plot_comparison(read_series(path), read_series(path_hot), min_count),
                     os.path.join(dirs["series"], f"{FILE_PREFIX}_comparison_{tag}.png"))


def main():
    ap = make_parser("Error statistics time series of model vs SAR drift.", workers=False, overwrite=False)
    args = ap.parse_args()
    check_args(ap, args)
    run(**vars(args))


if __name__ == "__main__":
    main()
