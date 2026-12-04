# Downloads training data, one year at a time, with data_pipeline.download_year.
# e.g. python download_training_data.py 2005 2006 --datasets rainfall,firms
# Progress goes to stdout and errors to stderr. Exits with code 1, listing what to rerun, if anything failed.

import argparse
import sys
from pathlib import Path
from data_pipeline import download_year, DATASETS, TRAINING_DIR


parser = argparse.ArgumentParser(description='Download training data, one year at a time.')
parser.add_argument('years', nargs='+', type=int)
parser.add_argument('--datasets', default='all', help=f"comma-separated, from {','.join(DATASETS)}")
parser.add_argument('--out', type=Path, default=TRAINING_DIR, help=f'output folder (default {TRAINING_DIR})')
args = parser.parse_args()

datasets = 'all' if args.datasets == 'all' else args.datasets.split(',')
failures = [f"{year} {dataset}" for year in args.years for dataset in download_year(year, datasets, args.out)]
if failures:
    print("FAILED (rerun these): " + ', '.join(failures), file=sys.stderr)
    sys.exit(1)
print("Done.")
