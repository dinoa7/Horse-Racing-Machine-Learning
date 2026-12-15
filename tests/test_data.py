import os

import pandas as pd
import pytest

from horse_ml.data import feature_matrix, load_races, random_row_split, split_report, time_race_split

DATA = os.path.join(os.path.dirname(__file__), "..", "neural_network", "cleaned_race_data.csv")


@pytest.fixture(scope="module")
def races():
    return load_races(DATA)


def test_time_split_keeps_races_whole_and_in_the_future(races):
    train, test = time_race_split(races, 0.1)
    assert len(train) + len(test) == len(races)
    assert set(train.race_id).isdisjoint(set(test.race_id))
    assert pd.to_datetime(train.date).max() < pd.to_datetime(test.date).min()
    rep = split_report(train, test)
    assert rep["races_in_both"] == 0
    assert rep["test_races_with_winner"] == 1.0
    assert 0 <= rep["test_races"] - round(races.race_id.nunique() * 0.1) <= 15  # rounded up to a full race day


def test_random_split_reproduces_the_original_problem(races):
    """Documents why the split was changed: most test races lose their winner."""
    train, test = random_row_split(races, 0.1, seed=42)
    rep = split_report(train, test)
    assert rep["mean_test_runners_per_race"] < 2.5
    assert rep["test_races_with_winner"] < 0.2
    assert rep["races_in_both"] == rep["test_races"]


def test_feature_matrix_has_fixed_columns(races):
    a = feature_matrix(races.head(50))
    b = feature_matrix(races.tail(50))
    assert list(a.columns) == list(b.columns)
    assert "win_odds" not in a.columns  # model must stay independent of the market
    assert not a.isna().any().any()
