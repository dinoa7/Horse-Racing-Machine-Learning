"""Compare models side by side on the same held-out races.

Default: the no-odds model (general_dataset/) against the with-odds model
(general_dataset/with_odds/), plus the market itself as the reference.

    # 1. no-odds model (the default pipeline)
    python neural_network/neural_net_regression.py --no-show
    cpp_simulation/build/monte_carlo --input general_dataset/sim_input.csv \\
        --output general_dataset/sim_output.csv --sigma-file general_dataset/residual_sigma.txt
    # 2. with-odds model
    python neural_network/neural_net_regression.py --no-show --with-odds --out-dir general_dataset/with_odds
    cpp_simulation/build/monte_carlo --input general_dataset/with_odds/sim_input.csv \\
        --output general_dataset/with_odds/sim_output.csv --sigma-file general_dataset/with_odds/residual_sigma.txt
    # 3. compare
    python scripts/compare_models.py --report reports/odds_comparison.md

Any set of runs can be compared: --run "Label=path/to/dir" (repeatable).
"""
import argparse
import os
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from evaluate import load  # noqa: E402
from horse_ml.backtest import run_backtest  # noqa: E402
from horse_ml.calibration import expected_calibration_error, reliability_table, score  # noqa: E402


def summarize(label, df, prob_col="win_probability"):
    s = score(df, prob_col)
    bt, _ = run_backtest(df.assign(win_probability=df[prob_col]))
    roi = dict(zip(["favorite", "top_pick", "ev_flat", "kelly"], bt["roi"]))
    return {
        "model": label,
        "top1_accuracy": s["top1_accuracy"],
        "brier": s["brier"],
        "log_loss": s["log_loss"],
        "ece": expected_calibration_error(reliability_table(df, prob_col)),
        "roi_top_pick": roi["top_pick"],
        "roi_ev_flat": roi["ev_flat"],
        "ev_bets": int(bt["bets"].iloc[2]),
        "kelly_final_bankroll": float(bt["final_bankroll"].iloc[3]),
    }


def compare(runs):
    rows, races = [], None
    for label, folder in runs:
        df = load(os.path.join(folder, "sim_output.csv"), os.path.join(folder, "sim_input.csv"))
        ids = set(df["race_id"])
        if races is not None and ids != races:
            raise SystemExit(f"{label}: evaluated on different races than the previous run")
        races = ids
        rows.append(summarize(label, df))
    # The market scored on the same races. Its own "+EV" set is empty by construction.
    market = summarize("Market (odds only)", df, "market_probability")
    market.update(roi_ev_flat=float("nan"), ev_bets=0, kelly_final_bankroll=float("nan"))
    rows.append(market)
    return pd.DataFrame(rows), len(races)


def to_markdown(table, n_races):
    def cell(col, v):
        if pd.isna(v):
            return "n/a"
        if col.startswith("roi") or col == "top1_accuracy":
            return f"{v:+.1%}" if col.startswith("roi") else f"{v:.1%}"
        if col == "kelly_final_bankroll":
            return f"{v:.1f}"
        return f"{v:.4f}" if isinstance(v, float) else str(v)

    cols = list(table.columns)
    lines = [f"# Model comparison on {n_races} held-out races\n",
             "| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in table.iterrows():
        lines.append("| " + " | ".join(cell(c, r[c]) for c in cols) + " |")
    lines.append("\nROI columns are flat 1-unit stakes. `roi_top_pick` for the market row is the "
                 "bet-the-favorite baseline. Kelly is quarter Kelly from a 100-unit bankroll.")
    return "\n".join(lines) + "\n"


def main(argv=None):
    data = os.path.join(REPO, "general_dataset")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", default=None, metavar="LABEL=DIR",
                   help="a folder holding sim_output.csv and sim_input.csv")
    p.add_argument("--report", default=None, help="write the table to this markdown file")
    args = p.parse_args(argv)
    runs = ([tuple(r.split("=", 1)) for r in args.run] if args.run else
            [("Form model, no odds", data), ("Form model + odds", os.path.join(data, "with_odds"))])

    table, n = compare(runs)
    md = to_markdown(table, n)
    print(md)
    if args.report:
        os.makedirs(os.path.dirname(os.path.abspath(args.report)), exist_ok=True)
        with open(args.report, "w") as f:
            f.write(md)
        print("Wrote", args.report)
    return table


if __name__ == "__main__":
    main()
