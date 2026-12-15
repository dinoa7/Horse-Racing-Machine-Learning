"""Loading, feature preparation and leak-free train/test splits.

The original pipeline split *rows* at random. A race has ~12 runners, so a
random 10% row sample leaves each test race with only 1-2 of its horses (and
usually not the winner), while the rest of that race sits in the training set.
That makes "pick the winner of each race" meaningless and lets the model see
the same race (same day, track, going, pace) in training and test.

`time_race_split` fixes that: whole races go to one side, and the test set is
the most recent races, which is how the model would actually be used.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# Features known before the race starts. win_odds is kept out on purpose so the
# model stays independent of the market, which the EV backtest depends on.
NUMERIC_FEATURES = [
    "draw",
    "horse_rating",
    "declared_weight",
    "horse_age",
    "actual_weight",
    "distance",
]
# Every race_class seen in the Kaggle HK dataset. Fixing the list keeps the
# one-hot columns identical across splits and subsets.
RACE_CLASSES = [0, 1, 2, 3, 4, 5, 6, 11, 12, 13]
META_COLUMNS = ["race_id", "horse_id", "won", "win_odds", "date"]
TARGET = "finish_time"


def load_races(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(NUMERIC_FEATURES + META_COLUMNS + [TARGET, "race_class", "result"]) - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing columns: {sorted(missing)}")
    return df


def feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Numeric features plus a fixed one-hot encoding of race_class."""
    x = df[NUMERIC_FEATURES].astype(float).copy()
    for c in RACE_CLASSES:
        x[f"race_class_{c}"] = (df["race_class"] == c).astype(int)
    return x


def time_race_split(df: pd.DataFrame, test_frac: float = 0.1) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Hold out roughly the latest `test_frac` of races: whole races, whole race days."""
    if not 0 < test_frac < 1:
        raise ValueError("test_frac must be between 0 and 1")
    race_dates = (
        df[["race_id", "date"]]
        .drop_duplicates("race_id")
        .assign(date=lambda r: pd.to_datetime(r["date"]))
        .sort_values(["date", "race_id"])
    )
    n_test = max(1, int(round(len(race_dates) * test_frac)))
    # Cut on a date boundary so one race day is never split across train and test.
    cutoff = race_dates["date"].iloc[-n_test]
    test_races = set(race_dates.loc[race_dates["date"] >= cutoff, "race_id"])
    if len(test_races) == len(race_dates):
        raise ValueError("test_frac leaves no races for training")
    is_test = df["race_id"].isin(test_races)
    return df[~is_test].copy(), df[is_test].copy()


def random_row_split(df: pd.DataFrame, test_frac: float = 0.1, seed: int = 42):
    """The original split, kept only so the old numbers can be reproduced."""
    from sklearn.model_selection import train_test_split

    train, test = train_test_split(df, test_size=test_frac, random_state=seed)
    return train.copy(), test.copy()


def split_report(train: pd.DataFrame, test: pd.DataFrame) -> dict:
    """Numbers that show whether a split is leak-free and usable per race."""
    test_races = test["race_id"].unique()
    field_size = test.groupby("race_id").size()
    return {
        "train_rows": len(train),
        "test_rows": len(test),
        "test_races": len(test_races),
        "races_in_both": int(np.isin(test_races, train["race_id"].unique()).sum()),
        "mean_test_runners_per_race": float(field_size.mean()),
        "test_races_with_winner": float(test.groupby("race_id")["won"].max().mean()),
        "train_date_max": str(train["date"].max()),
        "test_date_min": str(test["date"].min()),
    }


def sample_races(df: pd.DataFrame, n_races: int, seed: int = 0) -> pd.DataFrame:
    """Keep `n_races` whole races (for fast smoke tests and CI)."""
    races = df["race_id"].drop_duplicates().sample(n=min(n_races, df["race_id"].nunique()), random_state=seed)
    return df[df["race_id"].isin(races)].copy()
