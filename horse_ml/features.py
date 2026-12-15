"""Time-aware form features, built only from races on earlier days.

Everything a horse, jockey or trainer did on the same day as the race being
described is excluded, as well as everything after it. That makes the features
safe to compute once on the whole table and then split by time: a row never
sees its own result, its own race, or the future.

Three groups:
  * horse form: starts, win/place rates, average finishing position, last-3
    form, time lost to the field, days since last run, rating change
  * jockey and trainer strike rates (shrunk toward the field average so a
    rider with 2 rides and 1 win is not treated as a 50% jockey)
  * Elo ratings for horse, jockey and trainer, updated after each race day
    from every head-to-head result in each race
"""
from __future__ import annotations

import numpy as np
import pandas as pd

BASE_WIN_RATE = 0.08    # ~1 / average field size
BASE_PLACE_RATE = 0.24  # top 3
ELO_START = 1500.0
ELO_K = {"horse": 24.0, "jockey": 8.0, "trainer": 8.0}

FORM_FEATURES = [
    "h_starts", "h_win_rate", "h_place_rate", "h_avg_rel_pos", "h_last3_rel_pos",
    "h_last3_time_dev", "h_last3_lengths_behind", "h_days_since_last", "h_first_start",
    "h_rating_change",
    "j_starts", "j_win_rate", "t_starts", "t_win_rate",
    "h_elo", "j_elo", "t_elo",
]


def _race_level(df: pd.DataFrame) -> pd.DataFrame:
    """Per-run outcome columns used as raw material for the history features."""
    out = df.copy()
    out["date"] = pd.to_datetime(out["date"])
    g = out.groupby("race_id")
    field = g["result"].transform("size")
    out["field_size"] = field
    out["rel_pos"] = ((out["result"] - 1) / (field - 1).clip(lower=1)).clip(0, 1)
    # Seconds slower than the race average, clipped so an eased-down horse
    # (finishing 10 s behind) does not dominate anyone's history.
    out["time_dev"] = (out["finish_time"] - g["finish_time"].transform("mean")).clip(-3, 5)
    out["is_win"] = (out["won"] == 1).astype(float)
    out["is_place"] = (out["result"] <= 3).astype(float)
    return out


def _prior_day_totals(df: pd.DataFrame, key: str, cols: list[str]) -> pd.DataFrame:
    """Cumulative sums of `cols` per `key` over strictly earlier dates, aligned to df rows."""
    daily = df.groupby([key, "date"], sort=True)[cols].sum()
    daily["n"] = df.groupby([key, "date"], sort=True).size()
    prior = daily.groupby(level=0).cumsum() - daily  # exclude the current day
    return prior.reindex(pd.MultiIndex.from_frame(df[[key, "date"]])).set_axis(df.index)


def _last_n_mean(df: pd.DataFrame, key: str, col: str, n: int) -> pd.Series:
    """Mean of `col` over the entity's previous `n` runs on earlier days."""
    ordered = df.sort_values(["date", "race_id"])
    # One value per (entity, day) so same-day runs can never see each other.
    daily = ordered.groupby([key, "date"], sort=True)[col].mean()
    rolled = daily.groupby(level=0).transform(lambda s: s.shift(1).rolling(n, min_periods=1).mean())
    return rolled.reindex(pd.MultiIndex.from_frame(df[[key, "date"]])).set_axis(df.index)


def _shrunk_rate(successes, n, base, strength):
    return (successes + base * strength) / (n + strength)


def elo_ratings(df: pd.DataFrame, key: str, k: float) -> pd.Series:
    """Pre-race Elo for each run. Ratings change only after a race day is over.

    Each race is scored as a round robin: a runner's actual score is the share
    of rivals it beat, its expected score is the average Elo win expectancy
    against each rival.
    """
    ratings: dict = {}
    pre = np.empty(len(df))
    pos = {idx: i for i, idx in enumerate(df.index)}
    ordered = df.sort_values(["date", "race_id"])
    for _, day in ordered.groupby("date", sort=True):
        updates: dict = {}
        for _, race in day.groupby("race_id", sort=False):
            ids = race[key].to_numpy()
            r = np.array([ratings.get(i, ELO_START) for i in ids])
            for idx, val in zip(race.index, r):
                pre[pos[idx]] = val
            n = len(ids)
            if n < 2:
                continue
            result = race["result"].to_numpy()
            actual = (result[None, :] > result[:, None]).sum(1) + 0.5 * ((result[None, :] == result[:, None]).sum(1) - 1)
            actual = actual / (n - 1)
            expect = 1.0 / (1.0 + 10 ** ((r[None, :] - r[:, None]) / 400.0))
            expected = (expect.sum(1) - 0.5) / (n - 1)
            for i, delta in zip(ids, k * (actual - expected)):
                updates[i] = updates.get(i, 0.0) + delta
        for i, delta in updates.items():
            ratings[i] = ratings.get(i, ELO_START) + delta
    return pd.Series(pre, index=df.index)


def add_form_features(df: pd.DataFrame) -> pd.DataFrame:
    """Return df plus FORM_FEATURES. Safe to call before splitting by time."""
    d = _race_level(df)

    h = _prior_day_totals(d, "horse_id", ["is_win", "is_place", "rel_pos"])
    d["h_starts"] = h["n"].fillna(0.0)
    d["h_win_rate"] = _shrunk_rate(h["is_win"].fillna(0), d["h_starts"], BASE_WIN_RATE, 5)
    d["h_place_rate"] = _shrunk_rate(h["is_place"].fillna(0), d["h_starts"], BASE_PLACE_RATE, 5)
    d["h_avg_rel_pos"] = _shrunk_rate(h["rel_pos"].fillna(0), d["h_starts"], 0.5, 2)
    d["h_last3_rel_pos"] = _last_n_mean(d, "horse_id", "rel_pos", 3).fillna(0.5)
    d["h_last3_time_dev"] = _last_n_mean(d, "horse_id", "time_dev", 3).fillna(0.0)
    d["h_last3_lengths_behind"] = _last_n_mean(
        d.assign(lb=d["lengths_behind"].clip(0, 20)), "horse_id", "lb", 3).fillna(5.0)

    ordered = d.sort_values(["date", "race_id"])
    prev_date = ordered.groupby("horse_id")["date"].shift(1)
    prev_rating = ordered.groupby("horse_id")["horse_rating"].shift(1)
    d["h_first_start"] = prev_date.reindex(d.index).isna().astype(float)
    d["h_days_since_last"] = (d["date"] - prev_date.reindex(d.index)).dt.days.clip(upper=365).fillna(60.0)
    d["h_rating_change"] = (d["horse_rating"] - prev_rating.reindex(d.index)).fillna(0.0)

    for prefix, key in [("j", "jockey_id"), ("t", "trainer_id")]:
        tot = _prior_day_totals(d, key, ["is_win"])
        n = tot["n"].fillna(0.0)
        d[f"{prefix}_starts"] = np.log1p(n)
        d[f"{prefix}_win_rate"] = _shrunk_rate(tot["is_win"].fillna(0), n, BASE_WIN_RATE, 30)

    d["h_elo"] = elo_ratings(d, "horse_id", ELO_K["horse"])
    d["j_elo"] = elo_ratings(d, "jockey_id", ELO_K["jockey"])
    d["t_elo"] = elo_ratings(d, "trainer_id", ELO_K["trainer"])

    d["date"] = df["date"]  # keep the original string dates
    return d


def race_relative(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Z-score each column within its race: what matters is how a runner compares with its rivals."""
    g = df.groupby("race_id")[cols]
    mean, std = g.transform("mean"), g.transform("std").fillna(0.0)
    rel = (df[cols] - mean) / std.replace(0.0, 1.0)
    return rel.add_suffix("_rel")


# Columns compared with the rest of the field in the "form" feature set.
RELATIVE_BASE = ["draw", "horse_rating", "declared_weight", "horse_age", "actual_weight"]
RAW_CONTEXT = ["field_size", "distance", "h_first_start"]


def market_features(df: pd.DataFrame) -> pd.DataFrame:
    """The betting market's view of each runner, for the --with-odds model only.

    log of the odds-implied win probability (bookmaker margin removed), raw and
    relative to the field. The odds in this dataset are final win odds, so a
    model using them answers "can form add anything to the market?", not
    "can we predict without the market?".
    """
    raw = 1.0 / df["win_odds"].clip(lower=1.01)
    prob = raw / raw.groupby(df["race_id"]).transform("sum")
    out = pd.DataFrame({"mkt_log_prob": np.log(prob)}, index=df.index)
    out["mkt_log_prob_rel"] = race_relative(df.assign(mkt_log_prob=out["mkt_log_prob"]), ["mkt_log_prob"])
    return out


def form_feature_matrix(df_with_form: pd.DataFrame, with_odds: bool = False) -> pd.DataFrame:
    """Model inputs for --features form: every runner described relative to its rivals."""
    rel = race_relative(df_with_form, RELATIVE_BASE + FORM_FEATURES)
    parts = [rel, df_with_form[RAW_CONTEXT].astype(float)]
    if with_odds:
        parts.append(market_features(df_with_form))
    return pd.concat(parts, axis=1)
