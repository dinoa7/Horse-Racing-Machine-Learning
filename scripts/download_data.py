"""Rebuild cleaned_race_data.csv from the public Kaggle dataset.

Source: "Horse Racing in HK" by Graham Daley (kaggle.com/datasets/gdaley/hkracing),
files runs.csv and races.csv.

    pip install kagglehub
    python scripts/download_data.py             # download, clean, write both copies
    python scripts/download_data.py --check     # compare against the committed CSV, write nothing
    python scripts/download_data.py --raw-dir path/to/folder   # use runs.csv/races.csv you already have

kagglehub may ask for a Kaggle API token (kaggle.com -> Settings -> API).
"""
import argparse
import os
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATASET = "gdaley/hkracing"
TARGETS = [
    os.path.join(REPO, "neural_network", "cleaned_race_data.csv"),
    os.path.join(REPO, "general_dataset", "cleaned_race_data.csv"),
]

# Same list as the README ("Columns discarded during cleaning").
COLUMNS_DISCARDED = [
    'time1_y', 'time2_y', 'time3_y', 'time4_y', 'time5_y', 'time6_y', 'time7',
    'place_combination1', 'place_combination2', 'place_combination3', 'place_combination4',
    'place_dividend1', 'place_dividend2', 'place_dividend3', 'place_dividend4',
    'win_combination1', 'win_combination2', 'win_dividend1', 'win_dividend2',
    'position_sec1', 'position_sec2', 'position_sec3', 'position_sec4', 'position_sec5', 'position_sec6',
    'behind_sec1', 'behind_sec2', 'behind_sec3', 'behind_sec4', 'behind_sec5', 'behind_sec6',
    'horse_no',
    'race_no', 'config',
    'sec_time1', 'sec_time2', 'sec_time3',
    'sec_time4', 'sec_time5', 'sec_time6', 'sec_time7',
    'prize',
    'time1_x', 'time2_x', 'time3_x', 'time4_x', 'time5_x', 'time6_x',
    'place_odds',
]


def build_cleaned(runs: pd.DataFrame, races: pd.DataFrame) -> pd.DataFrame:
    """Join each run to its race and drop post-race and unused columns."""
    merged = runs.merge(races, on="race_id", how="left")
    return merged.drop(columns=[c for c in COLUMNS_DISCARDED if c in merged.columns])


def fetch_raw(raw_dir):
    if raw_dir is None:
        try:
            import kagglehub
        except ImportError:
            sys.exit("kagglehub is not installed. Run `pip install kagglehub`, or download the dataset "
                     f"from https://www.kaggle.com/datasets/{DATASET} and pass --raw-dir.")
        raw_dir = kagglehub.dataset_download(DATASET)
    runs = pd.read_csv(os.path.join(raw_dir, "runs.csv"))
    races = pd.read_csv(os.path.join(raw_dir, "races.csv"))
    return runs, races


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default=None, help="folder that already holds runs.csv and races.csv")
    p.add_argument("--check", action="store_true", help="compare with the existing CSV instead of writing")
    args = p.parse_args(argv)

    cleaned = build_cleaned(*fetch_raw(args.raw_dir))
    print(f"Built {len(cleaned)} rows x {len(cleaned.columns)} columns, {cleaned['race_id'].nunique()} races")

    if args.check:
        existing = pd.read_csv(TARGETS[0])
        try:
            pd.testing.assert_frame_equal(cleaned[existing.columns].reset_index(drop=True), existing,
                                          check_dtype=False)
        except (AssertionError, KeyError) as e:
            print("MISMATCH with", TARGETS[0])
            print(e)
            return 1
        print("MATCH: rebuilt data equals", TARGETS[0])
        return 0

    for path in TARGETS:
        cleaned.to_csv(path, index=False)
        print("Wrote", path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
