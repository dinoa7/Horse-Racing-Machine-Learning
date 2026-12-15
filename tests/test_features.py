import os

import numpy as np
import pandas as pd
import pytest

from horse_ml.data import load_races, time_race_split
from horse_ml.features import (
    ELO_START, FORM_FEATURES, add_form_features, elo_ratings, form_feature_matrix, race_relative,
)

DATA = os.path.join(os.path.dirname(__file__), "..", "neural_network", "cleaned_race_data.csv")


@pytest.fixture(scope="module")
def races():
    # First ~1500 races keep the test fast while giving horses real histories.
    df = load_races(DATA)
    return df[df.race_id < 1500].copy()


@pytest.fixture(scope="module")
def formed(races):
    return add_form_features(races)


def test_no_missing_values_and_row_order_kept(races, formed):
    assert len(formed) == len(races)
    assert (formed.index == races.index).all()
    assert not formed[FORM_FEATURES].isna().any().any()


def test_features_do_not_depend_on_the_future(races, formed):
    """Scramble every result on or after a cutoff day: earlier and same-day rows must not change."""
    cutoff = sorted(races.date.unique())[len(races.date.unique()) // 2]
    future = races.date >= cutoff
    scrambled = races.copy()
    rng = np.random.default_rng(0)
    for col in ["result", "won", "finish_time", "lengths_behind"]:
        scrambled.loc[future, col] = rng.permutation(scrambled.loc[future, col].to_numpy())
    again = add_form_features(scrambled)
    upto = races.date <= cutoff  # includes the cutoff day itself: same-day results are excluded too
    pd.testing.assert_frame_equal(formed.loc[upto, FORM_FEATURES], again.loc[upto, FORM_FEATURES])
    # Sanity: the scramble did change later features, so the test has teeth.
    assert not formed.loc[~upto, FORM_FEATURES].equals(again.loc[~upto, FORM_FEATURES])


def test_first_start_has_neutral_history(formed):
    first = formed[formed.h_first_start == 1]
    assert (first.h_starts == 0).all()
    assert np.allclose(first.h_win_rate, 0.08)
    assert np.allclose(first.h_elo, ELO_START)


def test_horse_history_matches_a_hand_count(races, formed):
    horse = races.horse_id.value_counts().index[0]
    runs = formed[formed.horse_id == horse].sort_values("date")
    raw = races[races.horse_id == horse].sort_values("date")
    assert list(runs.h_starts) == list(range(len(runs)))
    wins_before = raw.won.eq(1).cumsum().shift(1).fillna(0).to_numpy()
    expected = (wins_before + 0.08 * 5) / (np.arange(len(raw)) + 5)
    assert np.allclose(runs.h_win_rate, expected)


def test_jockey_rate_excludes_same_day_rides(races, formed):
    day = races.groupby(["jockey_id", "date"]).size().idxmax()  # a jockey with many rides in one day
    same_day = formed[(formed.jockey_id == day[0]) & (formed.date == day[1])]
    assert len(same_day) > 1
    assert same_day.j_win_rate.nunique() == 1
    assert same_day.j_elo.nunique() == 1


def test_elo_rewards_winning():
    df = pd.DataFrame({
        "race_id": [1, 1, 2, 2, 3, 3],
        "date": pd.to_datetime(["2000-01-01"] * 2 + ["2000-01-02"] * 2 + ["2000-01-03"] * 2),
        "horse_id": ["a", "b"] * 3,
        "result": [1, 2] * 3,
    })
    elo = elo_ratings(df, "horse_id", 24.0)
    assert list(elo[:2]) == [ELO_START, ELO_START]
    assert elo[2] == pytest.approx(ELO_START + 12) and elo[3] == pytest.approx(ELO_START - 12)
    assert elo[4] > elo[2] and elo[5] < elo[3]
    assert elo[4] + elo[5] == pytest.approx(2 * ELO_START)  # zero sum


def test_race_relative_is_centered_per_race(formed):
    rel = race_relative(formed, ["h_elo", "horse_rating"])
    means = rel.groupby(formed.race_id).mean().abs().max()
    assert (means < 1e-9).all()


def test_form_matrix_has_no_market_or_outcome_columns(formed):
    x = form_feature_matrix(formed)
    banned = {"win_odds", "won", "result", "finish_time", "lengths_behind", "time_dev", "rel_pos"}
    assert not any(c in banned or c.replace("_rel", "") in banned for c in x.columns)
    train, test = time_race_split(formed)
    assert list(form_feature_matrix(train).columns) == list(form_feature_matrix(test).columns)


def test_market_features_only_when_asked(formed):
    from horse_ml.features import market_features

    without = form_feature_matrix(formed)
    with_odds = form_feature_matrix(formed, with_odds=True)
    assert not any(c.startswith("mkt_") for c in without.columns)
    assert [c for c in with_odds.columns if c not in without.columns] == ["mkt_log_prob", "mkt_log_prob_rel"]
    m = market_features(formed)
    assert np.allclose(np.exp(m.mkt_log_prob).groupby(formed.race_id).sum(), 1.0)
