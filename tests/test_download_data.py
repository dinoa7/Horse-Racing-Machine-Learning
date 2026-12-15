import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "scripts"))
import download_data  # noqa: E402

DATA = os.path.join(os.path.dirname(__file__), "..", "neural_network", "cleaned_race_data.csv")


def test_build_cleaned_matches_committed_schema():
    """Synthetic runs/races with the Kaggle column names clean down to the committed columns."""
    runs_cols = (["race_id", "horse_no", "horse_id", "result", "won", "lengths_behind", "horse_age",
                  "horse_country", "horse_type", "horse_rating", "horse_gear", "declared_weight",
                  "actual_weight", "draw"]
                 + [f"position_sec{i}" for i in range(1, 7)] + [f"behind_sec{i}" for i in range(1, 7)]
                 + [f"time{i}" for i in range(1, 7)]
                 + ["finish_time", "win_odds", "place_odds", "trainer_id", "jockey_id"])
    races_cols = (["race_id", "date", "venue", "race_no", "config", "surface", "distance", "going",
                   "horse_ratings", "prize", "race_class"]
                  + [f"sec_time{i}" for i in range(1, 8)] + [f"time{i}" for i in range(1, 8)]
                  + [f"place_combination{i}" for i in range(1, 5)] + [f"place_dividend{i}" for i in range(1, 5)]
                  + ["win_combination1", "win_dividend1", "win_combination2", "win_dividend2"])
    runs = pd.DataFrame([[0] * len(runs_cols), [0] * len(runs_cols)], columns=runs_cols)
    races = pd.DataFrame([[0] * len(races_cols)], columns=races_cols)
    cleaned = download_data.build_cleaned(runs, races)
    committed_cols = list(pd.read_csv(DATA, nrows=1).columns)
    assert list(cleaned.columns) == committed_cols
    assert len(cleaned) == 2
