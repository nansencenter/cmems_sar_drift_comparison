#! /usr/bin/env python
"""
script to download SAR drift from CMEMS, month by month
- 10km grid
- roughly 24h separation between image pairs

The files of a month are those that START in that month: the first time stamp in the file name
(..._YYYYMMDDHHMMSS-YYYYMMDDHHMMSS.nc) is matched with the filter '*_YYYYMM*'. Files that are already present
are not downloaded again (sync), so an interrupted download can simply be started again.

The files are stored in the dataset's own directory structure below the output directory, e.g.
    <output>/SEAICE_GLO_SEAICE_L4_NRT_OBSERVATIONS_011_006/DTU-GLO-SEAICE_DRIFT-NORTH-L4-NRT-OBS/2024/05/*.nc
and sar_data.path in the evaluation configuration is the dataset directory (the one that contains the year
directories).

Credentials: run 'copernicusmarine login' once.

Example:
    python download_cmems_sar_drift.py 2024-05 2024-11 --output-directory /path/to/sar_data
"""

import sys
from argparse import ArgumentParser, ArgumentTypeError, RawDescriptionHelpFormatter
from datetime import datetime

import copernicusmarine


DATASET_ID = "DTU-GLO-SEAICE_DRIFT-NORTH-L4-NRT-OBS"


def parse_month(text):
    """'2024-05' or '202405' -> (2024, 5)"""
    for fmt in ("%Y-%m", "%Y%m"):
        try:
            d = datetime.strptime(text, fmt)
            return d.year, d.month
        except ValueError:
            pass
    raise ArgumentTypeError(f"'{text}' is not a month, use YYYY-MM")


def parse_args():
    p = ArgumentParser(description=__doc__, formatter_class=RawDescriptionHelpFormatter)
    p.add_argument("start_month", type=parse_month, help="first month to download, YYYY-MM")
    p.add_argument("end_month", type=parse_month, help="last month to download, YYYY-MM (inclusive)")
    p.add_argument("-o", "--output-directory", default=None,
                   help="where to download to (default: the current directory)")
    p.add_argument("--dry-run", action="store_true",
                   help="only check which files would be downloaded")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="list every downloaded file")
    args = p.parse_args()
    if args.end_month < args.start_month:
        p.error("end_month is before start_month")
    return args


def months(start, end):
    """(year, month) pairs from start to end, inclusive"""
    year, month = start
    while (year, month) <= end:
        yield year, month
        year, month = (year + 1, 1) if month == 12 else (year, month + 1)


def main():
    args = parse_args()
    options = {
            "dataset_id": DATASET_ID,
            "dataset_version": "default",
            "sync": True,
            }
    if args.output_directory:
        options["output_directory"] = args.output_directory
    if args.dry_run:
        options["dry_run"] = True
    verb = "would download" if args.dry_run else "downloaded"

    total = 0
    failed = []
    try:
        for year, month in months(args.start_month, args.end_month):
            label = f"{year}-{month:02d}"
            pattern = f"*_{year:04d}{month:02d}*"
            try:
                response = copernicusmarine.get(
                        filter=pattern,
                        **options,
                        )
            except Exception as e:  # keep going with the other months
                print(f"{label}: FAILED with {type(e).__name__}: {e}", flush=True)
                failed.append(label)
                continue

            n = response.number_of_files_to_download
            total += n
            if n == 0:
                print(f"{label}: no files to download with filter '{pattern}'", flush=True)
                continue
            print(f"{label}: {verb} {n} files", flush=True)
            if args.verbose:
                for f in getattr(response, "files", None) or []:
                    print(f"\t{str(f.file_path)}")
    except KeyboardInterrupt:
        print("Interrupted")
        failed.append("(interrupted)")

    print(f"Total: {verb} {total} files")
    if failed:
        print("Failed: " + ", ".join(failed))
        sys.exit(1)


if __name__ == "__main__":
    main()
