"""
script to download SAR drift from CMEMS
- 10km grid
- roughly 24h separation between image pairs
"""

import copernicusmarine
from argparse import ArgumentParser


def parse_args():
    p = ArgumentParser(description=__doc__)
    p.add_argument("pattern", default=None,
                   help="Glob pattern eg '*_20240[6-9]*' for filenames to follow")
    return p.parse_args()


def main():
    args = parse_args()

    response = copernicusmarine.get(
            dataset_id="DTU-GLO-SEAICE_DRIFT-NORTH-L4-NRT-OBS",
            dataset_version='default',
            sync=True,
            filter=args.pattern,
            )

    if response.number_of_files_to_download == 0:
         print(f"No files downloaded with options {kw}")
         return

    print(f"Downloaded {response.number_of_files_to_download} files:")
    for f in response.files:
        print(f'\t{str(f.file_path)}')


if __name__ == "__main__":
    main()
