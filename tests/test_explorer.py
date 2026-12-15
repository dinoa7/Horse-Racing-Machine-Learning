import os

import pytest

from horse_ml import explorer


@pytest.fixture(scope="module")
def runs():
    return explorer.load_runs(explorer.DEMO_DIR)


def test_demo_data_loads(runs):
    assert runs.race_id.nunique() > 600
    assert runs.groupby("race_id").market_probability.sum().sub(1).abs().max() < 1e-9
    h = explorer.headline(runs)
    assert 0.15 < h["model_top1"] < h["favorite_top1"] < 0.4


def test_race_card_and_index(runs):
    idx = explorer.race_index(runs)
    assert idx.date.is_monotonic_decreasing
    card = explorer.race_card(runs, idx.race_id.iloc[0])
    assert len(card) == idx.runners.iloc[0]
    assert card["Model win %"].is_monotonic_decreasing
    assert card["Model win %"].sum() == pytest.approx(100, abs=0.01)
    assert str(idx.model_pick.iloc[0]) == card.Horse.iloc[0]


def test_exotics_for_a_race(runs):
    ex = explorer.load_exotics(explorer.DEMO_DIR)
    one = explorer.race_exotics(ex, runs.race_id.iloc[0])
    assert set(one.Bet) == {"Quinella", "Exacta", "Trio", "Tierce"}
    assert explorer.race_exotics(None, 1).empty


def test_streamlit_app_renders_without_errors():
    testing = pytest.importorskip("streamlit.testing.v1")
    app = os.path.join(explorer.REPO, "app", "streamlit_app.py")
    at = testing.AppTest.from_file(app, default_timeout=60).run()
    assert not at.exception, [e.value for e in at.exception]
    assert len(at.metric) == 3
    assert len(at.dataframe) >= 3
    # Change the filter and the race; the page must still render.
    at.radio(key="filter").set_value("Model beat the favorite").run()
    assert not at.exception
    options = at.selectbox(key="race").options
    assert len(options) > 5
    at.selectbox(key="race").select_index(3).run()
    assert not at.exception
