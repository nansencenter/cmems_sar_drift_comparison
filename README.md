# CMEMS SAR drift comparison

Compare modelled sea-ice drift with SAR-derived sea-ice drift from the Copernicus Marine (CMEMS) product
`SEAICE_GLO_SEAICE_L4_NRT_OBSERVATIONS_011_006` (DTU Space, gridded 10 km ice displacement from pairs of SAR
scenes).

For every observed SAR drift vector a virtual buoy is released in the model and carried along by the model velocity
field over the same period. The model and observed displacements are then compared, and error statistics, heatmaps
and maps are produced. The configuration files in `config_files/` are set up for neXtSIM *Moorings* output, but any
model that writes sea-ice velocity on a regular grid (in some projection) can be used.

Conventions used everywhere:

- drifts are standardised to 24 h and given in **km/day**
- **bias = model − observation** (positive: the model is faster)
- directions are bearings measured from the map's vertical (+y of the model projection), **clockwise positive**
- a trajectory belongs to the date it **starts** on

## Contents

```
README.md
apptainer/
    conda.yml                       conda environment
    sar_drift_eval.def              Apptainer definition (environment + scripts)
config_files/
    example.toml                    all options, with comments
download/
    download_cmems_sar_drift.py     download the SAR drift files from CMEMS
src/
    eval_cmems_sar_drift.py         wrapper: runs the three stages in order
    eval_cmems_sar_drift.slurm.sh   Slurm batch script
    1_collocate_model_drift.py      stage 1: model drift along the observed trajectories
    2_plot_maps_heatmaps.py         stage 2: monthly summaries, heatmaps and maps
    3_save_stats.py                 stage 3: error statistics time series
    sidrift_common.py               code shared by the stages
```

## Installation

Python 3.11 or newer with numpy, netCDF4, pyproj and matplotlib; cartopy (coastlines, map axes) and cmocean
(colormap) are optional. Either:

```bash
conda env create -f apptainer/conda.yml        # then activate the environment named in the file
```

or build the container (see the comments at the top of `apptainer/sar_drift_eval.def` for the build and run
commands):

```bash
apptainer build sar_drift_eval.sif apptainer/sar_drift_eval.def
```

Without cartopy the maps are drawn on plain axes; if the coastline data cannot be loaded (for example on compute
nodes without internet) a warning is printed and the maps are drawn without coastlines
(`plot.coastlines = false` switches this off).

## Input data

**SAR observations** (`sar_data.path` in the configuration), organised by year and month:

```
<sar_data.path>/2024/05/ice_drift_polstereo_sarbased_north_20240501030601-20240502020826.nc
```

The start and end time of each trajectory are read from the **file name** (`YYYYMMDDHHMMSS-YYYYMMDDHHMMSS`), so
the names must not be changed. `download/download_cmems_sar_drift.py` downloads the files (edit to change the date filter)
```
apptainer exec --bind DOWNLOAD_DIR docker://copernicusmarine/copernicusmarine:latest \
    download_cmems_sar_drift.py
```

`download_cmems_sar_drift.py` downloads the files month by month (it needs the copernicusmarine package and a one-time copernicusmarine login).
Get help with arguments and options with:
```
apptainer exec docker://copernicusmarine/copernicusmarine:latest ./download_cmems_sar_drift.py --help
```
An example is
```
apptainer exec --bind DOWNLOAD_DIR docker://copernicusmarine/copernicusmarine:latest \
    ./download_cmems_sar_drift.py 2024-05 2024-11 --output-directory DOWNLOAD_DIR
```

A month's files are those that start in that month. Files that are already present are not downloaded again, a month that fails does not stop the others (the script ends with a list of failed months and exit code 1), and --dry-run only lists what would be downloaded. The files keep the dataset's directory structure, so sar_data.path is the dataset directory that contains the year directories:

Observation files with `status_flag != 0`, or whose trajectory spans more than one calendar day, are skipped.
Only the function `read_observation_dtu` in `1_collocate_model_drift.py` depends on the observation product: for
another product it needs a reader that returns lon/lat, the start and end positions (m) in the observation
projection, and the projection string.

**Model results**, in one directory per experiment (`MODEL_DATA_DIR`). The files are found with
`model_data.name_mask`, a `strftime` pattern relative to that directory, for example `Moorings_%Ym%m.nc` (monthly
files) or `Moorings_%Yd%j.nc` (daily files). The files can be of any length. They need:

- 2D longitude and latitude, and a regular grid in the projection given by `model_data.proj4_string`
- sea-ice velocity `siu`, `siv` in m/s, **aligned with the model grid** (x and y of the projection)
- sea ice concentration, and optionally other scalar variables (for example thickness)
- a time variable, preferably with a bounds variable (see below)

## Configuration

Copy `config_files/example.toml` (documented) or one of the neXtSIM configurations and edit it. The main sections:

| Section | Keys |
|---|---|
| `[sar_data]` | `path`: where the observation files are |
| `[output]` | `subdir`: output directory below each `MODEL_DATA_DIR`; `time_units`: time units in the output files |
| `[filters]` | `sic_threshold` (model concentration must exceed it, default 0.15); `max_velocity` (observed speed below it, km/day, default 30) |
| `[integration]` | `step_hours`: time step of the drift integration (default 1, never more than `time_res`) |
| `[hot_region]` | `enabled`, `percentile` (see below) |
| `[plot]` | `heatmaps`, `num_bins_heatmaps`, `direction_heatmaps`, `num_r_bins_heatmaps`, `num_th_bins_heatmaps`, `bias_maps`,
`scalar_histograms`, `scene_plots`, `coastlines`, `bias_range`, `arrow_stride`, `zoom_out_scene`, `min_count_month`, `min_count_scene`, optional `map_extent_model` |
| `[time_series]` | `group_by_month` or `grouping_interval_days` (1 = daily), `min_count` (intervals with fewer trajectories are not plotted) |
| `[model_data]` | `proj4_string`, `name_mask`, `time_res` (hours), `time_name`, `time_from_bounds`, and the tables `drift_variable_names` (`siu`, `siv`), `coordinate_names` (`longitude`, `latitude`) and `scalar_variable_names` (a list with `model_name`, `output_name`, `label`) |

Things to get right:

- **`proj4_string` must be the projection of the model grid** (the grid mapping in the model files). Stage 1 logs the
  grid size and spacing in that projection when it starts: for a 5 km model it should say 5000 m. A wrong
  `lat_ts` gives a wrong but regular spacing; a wrong ellipsoid makes the grid irregular and stops the run.
- **`scalar_variable_names` must contain an entry with `output_name = "sic_mod"`**; it is used for the concentration
  filter. The `label` is used for the axes of the scalar histograms.
- **`time_from_bounds`**: for averaged fields (for example 3-hourly means) each model level belongs at the centre of
  its averaging interval. If the time variable has a `bounds` attribute, the centres of the bounds are used
  (default). Stage 1 logs where the time stamps sit within the interval (0 = start, 0.5 = centre, 1 = end).
- `map_extent_model` (optional) is the extent of the monthly maps, `[x0, x1, y0, y1]` in metres in the model
  projection. It is not the same as the `map_extent` of the IABP plots, which is in NorthPolarStereo coordinates.

## Running

All stages together, from the repository root (the dates are the first and last trajectory *start* dates, inclusive):

```bash
python src/eval_cmems_sar_drift.py config_files/example.toml 2024-05-01 2024-11-30 \
    /path/to/model_results --workers 7 --timing
```

Several model directories can be given (they are processed with the same configuration, each with its own
output). Options:

| Option | Meaning |
|---|---|
| `--workers N` | process N (directory, month) tasks at a time in stages 1 and 2 |
| `--stages 1 2 3` | which stages to run, e.g. `--stages 2 3` to redo the plots and statistics |
| `--overwrite` | recompute existing output of stages 1 and 2 (in stage 1 this redoes every collocation) |
| `--no-plots` | stage 2: only write the monthly summary files |

The wrapper always prints the wall time of each stage at the end. Each stage can also be run on its own with the
same arguments, for example `python src/3_save_stats.py CONFIG START END MODEL_DIR`.

### Slurm

```bash
sbatch eval_cmems_sar_drift.slurm.sh CONFIG START END MODEL_DIR [MODEL_DIR ...] [options]
./eval_cmems_sar_drift.slurm.sh --help          # lists the arguments and options
```

The script sources a `.src` file that sets `RUN_COMMAND`: for example `apptainer exec <image>.sif` to run in the
container, or nothing to use the current environment. Set `--workers` to the number of allocated CPUs
(`--ntasks` × `--cpus-per-task`). The workers are separate processes of one Python job, so keep `--nodes=1`.

Resources: about 1 GB of memory per worker for a 1212 × 1332 model grid (mostly caches of model levels), so
`--mem-per-cpu=3G` is comfortable. Add `--bind` for the directories with data if you run in a container.

## What the stages do

### Stage 1: collocation (`1_collocate_model_drift.py`)

For every observation file in the period:

1. read the observed start and end positions and transform them to the model projection
2. integrate a virtual buoy from each start position through the model velocity from the observed start time to the
   observed end time (midpoint/RK2 scheme, bilinear interpolation in space, linear in time between model levels)
3. take the model scalars (concentration, ...) at the **mid-point of the integrated trajectory**, averaged over the
   model levels inside the trajectory period
4. write one file per observation file

A buoy that leaves the model grid or reaches a masked cell gets no model drift (NaN). Scenes for which the model has
no data covering the trajectory period are skipped with a message. Model levels are read one at a time and cached,
so daily and monthly model files both work.

### Stage 2: monthly summaries and figures (`2_plot_maps_heatmaps.py`)

The period is split into calendar months. For each month the collocated files are read scene by scene (memory does
not grow with the number of trajectories), keeping only trajectories that pass the filters (finite drift, model
concentration above `sic_threshold`, observed speed below `max_velocity`):

- **pass 1**: 2D histogram of model against observed speed, polar histogram (speed ratio against direction
  difference), daily error sums, and sums on the model grid
- **pass 2** (if `hot_region.enabled`): the same daily sums for the *hot* points, gridded bias for hot points, and
  scalar histograms for hot and cold points

Results are saved in `summary_<first>-<last>.nc`, and the figures are made from that file:

| Figure | Content |
|---|---|
| `heatmap_*.png` | model against observed speed with the hot-region contour; statistics for all and for hot points in the title |
| `heatmap_dirn_*.png` | polar heatmap of speed ratio and direction difference |
| `bias_maps_*.png` | mean bias per model grid cell for all, hot and cold points |
| `mean_maps_*.png` | monthly means per grid cell: bias with arrows showing the direction difference (vertical = none), model drift and observed drift (colour: speed, arrows: direction) |
| `scalar_histograms_*.png` | model scalars for hot and cold points |
| `scenes/<observation file>.png` | the same 1×3 figure for one scene, zoomed to the scene (`--scenes`) |

**Hot region.** The 2D speed histogram of a month is used to define the "hot" region: a point is hot if its
(model speed, observed speed) bin has a count at or above the `hot_region.percentile` percentile of the
*non-empty bins*. This is a percentile of bins, not of points: with sparse data a percentile of 50 can still contain
most of the points (the share of hot points is printed in the log and in the heatmap title). A higher percentile
gives a smaller hot region.

Cells with fewer than `min_count_month` vectors are not drawn in the maps. The counts and mean bias in the titles
are over all points.

### Stage 3: time series (`3_save_stats.py`)

The daily sums from stage 2 are grouped into intervals (daily by default) and the following statistics are computed
for each interval, as in the IABP comparison:

| Variable | Definition |
|---|---|
| `rms_drift_mod`, `rms_drift_obs` | RMS of the model / observed drift length |
| `rms_drift_uncert_obs` | √(std(dX)² + std(dY)²) / √2 of the observed displacements |
| `bias_{drift,dX,dY}` | mean of model − observation |
| `std_diff_{drift,dX,dY}` | standard deviation of model − observation |
| `rmse_{drift,dX,dY}` | RMS of model − observation |
| `trajectory_error` | RMS distance between the model and observed end points |
| `trajectory_count` | number of trajectories |

`drift` is the length of the displacement, `dX` and `dY` its components in the model projection.

## Output

Everything is written below `MODEL_DATA_DIR/<output.subdir>/`:

```
1_collocated_drift/<observation file>_eval.nc                    one file per scene
2_maps_heatmaps/summary_<first>-<last>.nc                        one file per month
2_maps_heatmaps/*.png                                            monthly figures
2_maps_heatmaps/scenes/*.png                                     scene figures (optional)
3_time_series/eval_cmems_sar_drift_<start>-<end>_errors.nc       statistics, all valid trajectories
3_time_series/eval_cmems_sar_drift_hot_region_<start>-<end>_errors.nc    statistics, hot region only
3_time_series/eval_cmems_sar_drift_{overview,comparison}_<start>-<end>.png
```

A collocated file has one entry per observed trajectory: `lon`, `lat`, `x_start`, `y_start`, `dx_obs`, `dy_obs`,
`dx_mod`, `dy_mod` (metres in the model projection, over the observed duration, which is stored in the attribute
`duration_s`) and the model scalars. The attributes also hold the model grid and projection, so the later stages
never open the model files.

### Re-running

- Files are written under a temporary name and renamed when complete, so an interrupted run leaves no partial files.
- Stage 1 skips scenes whose collocated file exists. Changing the model data, the projection, the integration step or
  the scalars requires `--overwrite` (or deleting the files).
- Stage 2 recomputes a month if its summary is missing, a collocated file is newer, or the settings that the summary
  depends on changed (hot region on/off and percentile, filters, scalars). The monthly figures are redrawn every time;
  scene figures are skipped if they exist.
- Stage 3 recomputes everything each time (it is fast).

## Troubleshooting

- **"The model grid is not regular in the projection"**: `model_data.proj4_string` does not match the model grid.
- **Grid spacing in the log is not what you expect** (for example 5357 m instead of 5000 m): wrong `lat_ts` in
  `proj4_string`.
- **"model data do not cover …"**: no model file for that period (or the model run ends before the scene); the scene
  is skipped.
- **No coastlines / "coastlines not drawn" warning**: cartopy cannot find or download its Natural Earth data; use the
  `.def` file (which includes the data), pre-download it on a login node, or set `plot.coastlines = false`.
- **A run is much slower with many workers than with one**: compare wall and CPU time in the `--timing` table of stage
  1 (`cpu/wall` near 100 % means the workers are computing, well below means they are waiting) and check that the
  number of workers does not exceed the CPUs the job may use (`nproc`).
- **Hot region contains almost all points**: see "Hot region" above.

## Data

SAR drift observations: DTU Space, distributed by the Copernicus Marine Service
(`SEAICE_GLO_SEAICE_L4_NRT_OBSERVATIONS_011_006`, dataset `DTU-GLO-SEAICE_DRIFT-NORTH-L4-NRT-OBS`).
