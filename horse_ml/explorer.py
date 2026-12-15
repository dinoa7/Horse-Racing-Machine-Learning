"""Data access for the Streamlit race explorer. No Streamlit imports here, so it is unit-testable."""
from __future__ import annotations

import os

import pandas as pd

from horse_ml.backtest import market_probability

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LIVE_DIR = os.path.join(REPO, "general_dataset")
DEMO_DIR = os.path.join(REPO, "app", "demo_data")


def find_data_dir() -> tuple[str, bool]:
    """Use your own pipeline output if it exists, else the bundled demo run. Returns (dir, is_demo)."""
    if all(os.path.exists(os.path.join(LIVE_DIR, f)) for f in ("sim_output.csv", "sim_input.csv")):
        return LIVE_DIR, False
    return DEMO_DIR, True


def load_runs(data_dir: str) -> pd.DataFrame:
    """One row per runner: model and market probabilities, edge, and what actually happened."""
    out = pd.read_csv(os.path.join(data_dir, "sim_output.csv"))
    inp = pd.read_csv(os.path.join(data_dir, "sim_input.csv"))
    extra = [c for c in ("date", "result", "predicted_finish_time") if c in inp.columns]
    df = out.merge(inp[["race_id", "horse_id"] + extra], on=["race_id", "horse_id"], how="left")
    df["won"] = df["won"].astype(int)
    df = df[df["win_odds"] > 1.0].copy()
    df["market_probability"] = market_probability(df)
    df["fair_odds"] = 1.0 / df["win_probability"].clip(lower=1e-6)
    df["expected_value"] = df["win_probability"] * df["win_odds"] - 1.0
    for col in ("top2_probability", "top3_probability", "result", "date"):
        if col not in df.columns:
            df[col] = pd.NA
    return df


def load_exotics(data_dir: str) -> pd.DataFrame | None:
    path = os.path.join(data_dir, "exotics.csv")
    if not os.path.exists(path):
        return None
    return pd.read_csv(path, dtype={"combination": str})


def race_index(runs: pd.DataFrame) -> pd.DataFrame:
    """One row per race for the picker, newest first."""
    g = runs.groupby("race_id")
    top = runs.loc[g["win_probability"].idxmax()].set_index("race_id")
    fav = runs.loc[g["win_odds"].idxmin()].set_index("race_id")
    idx = pd.DataFrame({
        "date": g["date"].first(),
        "runners": g.size(),
        "model_pick": top["horse_id"],
        "model_pick_won": top["won"] == 1,
        "favorite": fav["horse_id"],
        "favorite_won": fav["won"] == 1,
    }).reset_index()
    return idx.sort_values(["date", "race_id"], ascending=False).reset_index(drop=True)


def race_card(runs: pd.DataFrame, race_id) -> pd.DataFrame:
    """The runners of one race, most likely winner first, ready to display."""
    race = runs[runs["race_id"] == race_id].sort_values("win_probability", ascending=False)
    card = pd.DataFrame({
        "Horse": race["horse_id"].astype(str),
        "Model win %": 100 * race["win_probability"],
        "Market win %": 100 * race["market_probability"],
        "Odds": race["win_odds"],
        "Model fair odds": race["fair_odds"],
        "Expected value": race["expected_value"],
        "Model top-3 %": 100 * pd.to_numeric(race["top3_probability"], errors="coerce"),
        "Finished": race["result"],
    })
    return card.reset_index(drop=True)


def race_exotics(exotics: pd.DataFrame | None, race_id) -> pd.DataFrame:
    if exotics is None:
        return pd.DataFrame(columns=["Bet", "Combination", "Model %", "Result"])
    ex = exotics[exotics["race_id"] == race_id]
    label = {1: "Hit", 0: "", -1: "Unknown"}
    return pd.DataFrame({
        "Bet": ex["bet_type"].str.capitalize(),
        "Combination": ex["combination"],
        "Model %": 100 * ex["probability"],
        "Result": ex["hit"].map(label),
    }).reset_index(drop=True)


def headline(runs: pd.DataFrame) -> dict:
    idx = race_index(runs)
    return {
        "races": len(idx),
        "runners": len(runs),
        "model_top1": float(idx["model_pick_won"].mean()),
        "favorite_top1": float(idx["favorite_won"].mean()),
        "first_date": str(runs["date"].min()),
        "last_date": str(runs["date"].max()),
    }
