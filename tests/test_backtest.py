import numpy as np
import pandas as pd
import pytest

from horse_ml.backtest import kelly_fraction, market_probability, max_drawdown, max_drawdown_units, run_backtest
from horse_ml.calibration import expected_calibration_error, reliability_table, score


def two_races():
    # Race 1: favorite (odds 2.0) wins. Model likes horse b at odds 5.0 (p=0.4, EV=+1.0).
    # Race 2: favorite loses, the 10.0 shot wins; model likes it (p=0.3, EV=+2.0).
    return pd.DataFrame({
        "race_id":         [1, 1, 1, 2, 2, 2],
        "horse_id":        ["a", "b", "c", "d", "e", "f"],
        "date":            ["2005-01-01"] * 3 + ["2005-01-02"] * 3,
        "win_probability": [0.35, 0.40, 0.25, 0.50, 0.20, 0.30],
        "won":             [1, 0, 0, 0, 0, 1],
        "win_odds":        [2.0, 5.0, 4.0, 1.8, 6.0, 10.0],
    })


def test_market_probability_sums_to_one_per_race():
    df = two_races()
    mp = market_probability(df)
    assert np.allclose(mp.groupby(df.race_id).sum(), 1.0)


def test_kelly_fraction_known_values():
    # p=0.4 at decimal odds 5 -> (0.4*5-1)/4 = 0.25 ; no edge -> 0
    assert kelly_fraction(np.array([0.4]), np.array([5.0]))[0] == pytest.approx(0.25)
    assert kelly_fraction(np.array([0.1]), np.array([5.0]))[0] == 0.0


def test_max_drawdown():
    assert max_drawdown(np.array([100, 120, 90, 130, 65])) == pytest.approx(0.5)
    assert max_drawdown(np.array([100, 110, 120])) == 0.0
    assert max_drawdown_units(np.array([100, 120, 90, 130, 65])) == pytest.approx(65)


def test_flat_strategies_hand_computed():
    table, curves = run_backtest(two_races(), edge=0.0, kelly_frac=0.25)
    t = table.set_index("name")
    fav = t.loc["Favorite, flat 1u (baseline)"]
    assert fav.bets == 2 and fav.profit == pytest.approx(1.0 - 1.0)   # +1 then -1
    top = t.loc["Model top pick, flat 1u"]
    assert top.bets == 2 and top.profit == pytest.approx(-1.0 + -1.0)  # b loses, d loses
    ev = t.loc["Model +EV (edge>0%), flat 1u"]
    # +EV rows: b (1.0), c (0.0 -> not >0), e (0.2), f (2.0) -> b, e, f
    assert ev.bets == 3
    assert ev.profit == pytest.approx(-1 - 1 + 9)
    assert ev.roi == pytest.approx(7 / 3)
    for c in curves.values():
        assert c[0] == pytest.approx(100.0)


def test_kelly_compounds_and_caps_exposure():
    table, curves = run_backtest(two_races(), edge=0.0, kelly_frac=0.25, max_race_exposure=0.2)
    k = table[table.name.str.contains("Kelly")].iloc[0]
    # Race 1: only b, f = 0.25*0.25 = 0.0625 -> stake 6.25, loses -> 93.75
    # Race 2: e f=0.25*(0.2*6-1)/5=0.01, f: 0.25*(2.0/9)=0.0556 -> total 0.0656 (< cap)
    bank1 = 100 - 6.25
    s_e = bank1 * 0.25 * (0.2 / 5)
    s_f = bank1 * 0.25 * (2.0 / 9)
    expected = bank1 - s_e + s_f * 9
    assert k.final_bankroll == pytest.approx(expected)
    assert k.bets == 3
    assert k.max_drawdown_pct == pytest.approx(6.25 / 100)
    assert pd.isna(table.iloc[0].max_drawdown_pct)


def test_calibration_perfect_and_bins():
    rng = np.random.default_rng(0)
    p = rng.uniform(0.01, 0.6, 20000)
    df = pd.DataFrame({"race_id": np.arange(len(p)) // 10, "win_probability": p,
                       "won": (rng.uniform(size=len(p)) < p).astype(int)})
    rel = reliability_table(df, "win_probability", n_bins=10)
    assert len(rel) == 10 and rel.runners.sum() == len(df)
    assert expected_calibration_error(rel) < 0.02
    s = score(df, "win_probability")
    assert 0 < s["brier"] < 0.25
