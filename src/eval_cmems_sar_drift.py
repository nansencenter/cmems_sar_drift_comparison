#! /usr/bin/env python
"""
Run the SAR drift evaluation: collocate the model drift with the SAR trajectories (1), make the monthly
summaries, heatmaps and maps (2), and save the error statistics time series (3).

Usage:
  python run_sar_evaluation.py CONFIG.toml START_DATE END_DATE MODEL_DATA_DIR [MODEL_DATA_DIR ...]
         [--workers N] [--overwrite] [--timing] [--scenes] [--no-plots] [--stages 1 2 3] [--test]

  --workers N   (directory, month) tasks of stages 1 and 2 run N at a time
  --overwrite   recompute existing output of stages 1 and 2 (stage 1 redoes every collocation: use with care,
                perhaps together with --stages 2 3)
  --stages      which stages to run (default: all), e.g. "--stages 2 3" to redo the plots and statistics
  --test        only collocate one scene (stage 1) and stop
"""
modules = [
        __import__("1_collocate_model_drift"),
        __import__("2_plot_maps_heatmaps"),
        __import__("3_save_stats"),
        ]

from sidrift_common import check_args, load_config, make_parser


def run(config, start_date, end_date, model_data_dirs, stages=(1, 2, 3), workers=1, overwrite=False, no_plots=False):
    """Run the requested stages in order."""
    common = dict(config=config, start_date=start_date, end_date=end_date, model_data_dirs=model_data_dirs)

    # collocate first
    if 1 in stages:
        modules[0].run(**common, workers=workers, overwrite=overwrite)
    # plotting and histograms
    if 2 in stages:
        modules[1].run(**common, workers=workers, overwrite=overwrite, no_plots=no_plots)
    # save and plot time series
    if 3 in stages:
        modules[2].run(**common)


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
