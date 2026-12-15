"""Betting backtest on the simulator's win probabilities.

Odds are Hong Kong win odds, i.e. decimal odds: a winning 1-unit bet at 9.7
returns 9.7 units (8.7 profit). Races are settled in date order so the
Kelly bankroll compounds the way it would in real use.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

REQUIRED = ["race_id", "horse_id", "win_probability", "won", "win_odds"]


@dataclass
class StrategyResult:
    name: str
    bets: int
    races_bet: int
    staked: float
    profit: float
    roi: float
    hit_rate: float
    max_drawdown_units: float
    max_drawdown_pct: float  # only meaningful when stakes scale with the bankroll (Kelly)
    final_bankroll: float

    def as_dict(self) -> dict:
        return asdict(self)


def market_probability(df: pd.DataFrame) -> pd.Series:
    """Implied win probability with the bookmaker margin removed per race."""
    raw = 1.0 / df["win_odds"]
    return raw / raw.groupby(df["race_id"]).transform("sum")


def _order_races(df: pd.DataFrame) -> pd.DataFrame:
    missing = set(REQUIRED) - set(df.columns)
    if missing:
        raise ValueError(f"backtest input is missing columns: {sorted(missing)}")
    df = df[df["win_odds"] > 1.0].copy()
    sort_cols = ["date", "race_id"] if "date" in df.columns else ["race_id"]
    return df.sort_values(sort_cols + ["horse_id"]).reset_index(drop=True)


def max_drawdown(curve: np.ndarray) -> float:
    """Largest peak-to-trough fall, as a fraction of the peak."""
    if len(curve) == 0:
        return 0.0
    peak = np.maximum.accumulate(curve)
    with np.errstate(divide="ignore", invalid="ignore"):
        dd = np.where(peak > 0, (peak - curve) / peak, 0.0)
    return float(dd.max())


def max_drawdown_units(curve: np.ndarray) -> float:
    """Largest peak-to-trough fall in units."""
    if len(curve) == 0:
        return 0.0
    return float((np.maximum.accumulate(curve) - curve).max())


def _flat(df: pd.DataFrame, picks: pd.Series, name: str, bankroll: float):
    """1 unit on every selected row; bankroll curve is sampled per race."""
    bets = df[picks]
    profit_per_bet = np.where(bets["won"] == 1, bets["win_odds"] - 1.0, -1.0)
    per_race = pd.Series(profit_per_bet, index=bets.index).groupby(bets["race_id"], sort=False).sum()
    all_races = df["race_id"].drop_duplicates()
    per_race = per_race.reindex(all_races, fill_value=0.0)
    curve = bankroll + np.concatenate([[0.0], per_race.cumsum().to_numpy()])
    staked = float(len(bets))
    profit = float(profit_per_bet.sum())
    res = StrategyResult(
        name=name,
        bets=len(bets),
        races_bet=int(bets["race_id"].nunique()),
        staked=staked,
        profit=profit,
        roi=profit / staked if staked else 0.0,
        hit_rate=float((bets["won"] == 1).mean()) if len(bets) else 0.0,
        max_drawdown_units=max_drawdown_units(curve),
        max_drawdown_pct=float("nan"),
        final_bankroll=float(curve[-1]),
    )
    return res, curve


def kelly_fraction(p: np.ndarray, odds: np.ndarray) -> np.ndarray:
    """Full-Kelly stake fraction for a decimal-odds bet; 0 when there is no edge."""
    b = odds - 1.0
    f = (p * odds - 1.0) / b
    return np.clip(f, 0.0, None)


def _kelly(df: pd.DataFrame, edge: float, fraction: float, max_race_exposure: float,
           bankroll: float, name: str):
    bank = bankroll
    curve = [bank]
    bets = races_bet = wins = 0
    staked = profit = 0.0
    for _, race in df.groupby("race_id", sort=False):
        p = race["win_probability"].to_numpy()
        o = race["win_odds"].to_numpy()
        ev = p * o - 1.0
        f = np.where(ev > edge, fraction * kelly_fraction(p, o), 0.0)
        total = f.sum()
        if total > max_race_exposure:
            f *= max_race_exposure / total
        stakes = f * bank
        if stakes.sum() > 0:
            won = race["won"].to_numpy() == 1
            race_profit = float(np.sum(np.where(won, stakes * (o - 1.0), -stakes)))
            n = int((stakes > 0).sum())
            bets += n
            races_bet += 1
            wins += int(np.sum(won & (stakes > 0)))
            staked += float(stakes.sum())
            profit += race_profit
            bank += race_profit
        curve.append(bank)
    curve = np.array(curve)
    res = StrategyResult(
        name=name,
        bets=bets,
        races_bet=races_bet,
        staked=staked,
        profit=profit,
        roi=profit / staked if staked else 0.0,
        hit_rate=wins / bets if bets else 0.0,
        max_drawdown_units=max_drawdown_units(curve),
        max_drawdown_pct=max_drawdown(curve),
        final_bankroll=float(bank),
    )
    return res, curve


def run_backtest(df: pd.DataFrame, edge: float = 0.0, kelly_frac: float = 0.25,
                 max_race_exposure: float = 0.2, bankroll: float = 100.0):
    """Run every strategy. Returns (results table, {name: bankroll curve})."""
    df = _order_races(df)
    df["market_probability"] = market_probability(df)
    df["ev"] = df["win_probability"] * df["win_odds"] - 1.0

    fav_idx = df.groupby("race_id", sort=False)["win_odds"].idxmin()
    top_idx = df.groupby("race_id", sort=False)["win_probability"].idxmax()

    runs = [
        _flat(df, df.index.isin(fav_idx), "Favorite, flat 1u (baseline)", bankroll),
        _flat(df, df.index.isin(top_idx), "Model top pick, flat 1u", bankroll),
        _flat(df, df["ev"] > edge, f"Model +EV (edge>{edge:.0%}), flat 1u", bankroll),
        _kelly(df, edge, kelly_frac, max_race_exposure, bankroll,
               f"Model +EV, {kelly_frac:g} Kelly"),
    ]
    table = pd.DataFrame([r.as_dict() for r, _ in runs])
    curves = {r.name: c for r, c in runs}
    return table, curves
