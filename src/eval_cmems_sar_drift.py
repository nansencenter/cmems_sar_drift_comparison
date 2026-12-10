#! /usr/bin/env python
"""
Run the SAR drift evaluation: collocate the model drift with the SAR trajectories (1), make the monthly
summaries, heatmaps and maps (2), and save the error statistics time series (3).

Usage:
  python run_sar_evaluation.py CONFIG.toml START_DATE END_DATE MODEL_DATA_DIR [MODEL_DATA_DIR ...]
         [--workers N] [--overwrite] [--no-plots] [--stages 1 2 3]

  --workers N   (directory, month) tasks of stages 1 and 2 run N at a time
  --overwrite   recompute existing output of stages 1 and 2 (stage 1 redoes every collocation: use with care,
                perhaps together with --stages 2 3)
  --stages      which stages to run (default: all), e.g. "--stages 2 3" to redo the plots and statistics
"""
import time

modules = [
        __import__("1_collocate_model_drift"),
        __import__("2_plot_maps_heatmaps"),
        __import__("3_save_stats"),
        ]

from sidrift_common import check_args, load_config, make_parser


def format_time(t):
    if t < 60:
        return f"{t:.1f} s"
    if t < 3600:
        return f"{int(t // 60)} min {t % 60:.0f} s"
    return f"{int(t // 3600)} h {int(t % 3600 // 60)} min"


def print_summary(timings, total):
    """Wall time of each stage that was started, and of the whole run."""
    print("\nTiming summary (wall time):")
    for stage, (name, elapsed, status) in sorted(timings.items()):
        note = "" if status == "done" else f"  [{status}]"
        print(f"  {name:36s} {format_time(elapsed):>12s}  ({100 * elapsed / max(total, 1e-9):3.0f} %){note}")
    print(f"  {'total':36s} {format_time(total):>12s}")


def run(config, start_date, end_date, model_data_dirs, stages=(1, 2, 3), workers=1, overwrite=False, no_plots=False):
    """Run the requested stages in order and print the time each took; with test only one scene is collocated."""
    common = dict(config=config, start_date=start_date, end_date=end_date, model_data_dirs=model_data_dirs)
    steps = [
        (1, "1 collocate model drift",
         lambda: modules[0].run(**common, workers=workers, overwrite=overwrite)),
        (2, "2 maps, heatmaps and summaries",
         lambda: modules[1].run(**common, workers=workers, overwrite=overwrite, no_plots=no_plots)),
        (3, "3 statistics time series", lambda: modules[2].run(**common)),
    ]
    timings = {}
    t_total = time.perf_counter()
    try:
        for stage, name, func in steps:
            if stage not in stages:
                continue
            t0, status = time.perf_counter(), "failed"
            try:
                func()
                status = "done"
            finally:
                timings[stage] = (name, time.perf_counter() - t0, status)
    finally:
        print_summary(timings, time.perf_counter() - t_total)


def parse_args():
    """
    parse command line inputs

    Returns
    -------
    opts : dict
    """
    p = make_parser(description=__doc__.split("\n\n")[0])
    p.add_argument("--no-plots", action="store_true", help="stage 2: only write the monthly summary files")
    p.add_argument("--stages", type=int, nargs="+", choices=[1, 2, 3], default=[1, 2, 3],
                   help="stages to run (default: 1 2 3)")
    args = p.parse_args()
    check_args(p, args)
    opts = vars(args)
    opts["stages"] = tuple(sorted(set(opts["stages"])))
    return opts


if __name__ == "__main__":
    opts = parse_args()
    run(**opts)
