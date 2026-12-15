"""Probability quality: Brier score, log loss, top-1 accuracy and reliability bins."""
from __future__ import annotations

import numpy as np
import pandas as pd

EPS = 1e-7


def score(df: pd.DataFrame, prob_col: str) -> dict:
    p = df[prob_col].clip(EPS, 1 - EPS).to_numpy()
    y = (df["won"] == 1).to_numpy().astype(float)
    top = df.loc[df.groupby("race_id")[prob_col].idxmax()]
    return {
        "source": prob_col,
        "races": int(df["race_id"].nunique()),
        "top1_accuracy": float((top["won"] == 1).mean()),
        "brier": float(np.mean((p - y) ** 2)),
        "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
    }


def reliability_table(df: pd.DataFrame, prob_col: str, n_bins: int = 10) -> pd.DataFrame:
    """Group predictions into equal-count bins and compare predicted vs observed win rate."""
    bins = pd.qcut(df[prob_col].rank(method="first"), q=n_bins, labels=False)
    out = (
        df.assign(bin=bins, y=(df["won"] == 1).astype(float))
        .groupby("bin")
        .agg(mean_predicted=(prob_col, "mean"), observed_rate=("y", "mean"), runners=("y", "size"))
        .reset_index(drop=True)
    )
    return out


def expected_calibration_error(table: pd.DataFrame) -> float:
    w = table["runners"] / table["runners"].sum()
    return float(np.sum(w * (table["mean_predicted"] - table["observed_rate"]).abs()))
