"""Score the simulator's win probabilities and backtest betting strategies.

    python scripts/evaluate.py                       # uses general_dataset/ outputs
    python scripts/evaluate.py --report-dir reports  # also writes plots + markdown

Reads sim_output.csv (from the C++ simulator) and sim_input.csv (from training,
for race dates), then prints:
  * Brier score, log loss and top-1 accuracy for the model and for the market
    (odds-implied probabilities with the bookmaker margin removed)
  * a reliability table (predicted vs observed win rate)
  * ROI, hit rate and max drawdown for: bet the favorite, model top pick,
    flat-stake +EV bets and fractional Kelly +EV bets
"""
import argparse
import os
import sys

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from horse_ml.backtest import market_probability, run_backtest  # noqa: E402
from horse_ml.calibration import expected_calibration_error, reliability_table, score  # noqa: E402


def load(sim_output, sim_input):
    out = pd.read_csv(sim_output)
    if os.path.exists(sim_input):
        inp = pd.read_csv(sim_input)
        extra = [c for c in ("date", "result") if c in inp.columns]
        if extra:
            out = out.merge(inp[["race_id", "horse_id"] + extra], on=["race_id", "horse_id"], how="left")
    out["won"] = out["won"].astype(int)
    out = out[out["win_odds"] > 1.0].copy()
    out["market_probability"] = market_probability(out)
    return out


def fmt_pct(x):
    return f"{x:+.1%}"


def place_scores(df):
    """Brier score of the simulator's top-2 and top-3 probabilities vs an equal-chance baseline."""
    need = {"top2_probability", "top3_probability", "result"}
    if not need <= set(df.columns) or df["result"].isna().any():
        return None
    field = df.groupby("race_id")["result"].transform("size")
    rows = []
    for k, col in ((2, "top2_probability"), (3, "top3_probability")):
        y = (df["result"] <= k).astype(float)
        base = (k / field).clip(upper=1.0)
        rows.append({"outcome": f"top {k}", "base_rate": float(y.mean()),
                     "brier_model": float(((df[col] - y) ** 2).mean()),
                     "brier_equal_chance": float(((base - y) ** 2).mean())})
    return pd.DataFrame(rows)


def fmt_dd(v):
    return "n/a" if pd.isna(v) else f"{v:.1%}"


def main(argv=None):
    data = os.path.join(REPO, "general_dataset")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--sim-output", default=os.path.join(data, "sim_output.csv"))
    p.add_argument("--sim-input", default=os.path.join(data, "sim_input.csv"))
    p.add_argument("--edge", type=float, default=0.0, help="min expected value to place a +EV bet")
    p.add_argument("--kelly", type=float, default=0.25, help="Kelly fraction")
    p.add_argument("--report-dir", default=None, help="write plots and report.md here")
    args = p.parse_args(argv)

    df = load(args.sim_output, args.sim_input)

    scores = pd.DataFrame([score(df, "win_probability"), score(df, "market_probability")])
    scores["source"] = ["Model (simulator)", "Market (odds)"]
    rel_model = reliability_table(df, "win_probability")
    rel_market = reliability_table(df, "market_probability")
    scores["ece"] = [expected_calibration_error(rel_model), expected_calibration_error(rel_market)]

    table, curves = run_backtest(df, edge=args.edge, kelly_frac=args.kelly)

    pd.set_option("display.width", 160)
    print("\n=== Probability quality (lower Brier / log loss / ECE is better) ===")
    print(scores.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== Reliability, model (10 equal-count bins) ===")
    print(rel_model.to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("\n=== Betting backtest (1u flat stakes, Kelly from a 100u bankroll) ===")
    print("Flat staking does not stop at zero, so its drawdown is in units; Kelly's is a share of the peak.")
    show = table.copy()
    show["roi"] = show["roi"].map(fmt_pct)
    show["hit_rate"] = show["hit_rate"].map(lambda v: f"{v:.1%}")
    show["max_drawdown_pct"] = show["max_drawdown_pct"].map(fmt_dd)
    print(show.to_string(index=False, float_format=lambda v: f"{v:.2f}"))

    place = place_scores(df)
    if place is not None:
        print("\n=== Finishing in the first two / first three (Brier, lower is better) ===")
        print(place.to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    if args.report_dir:
        write_report(args.report_dir, df, scores, rel_model, rel_market, table, curves)
    return scores, table


def write_report(out_dir, df, scores, rel_model, rel_market, table, curves):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(out_dir, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6, 6))
    lim = max(rel_model["mean_predicted"].max(), rel_model["observed_rate"].max(),
              rel_market["mean_predicted"].max(), rel_market["observed_rate"].max()) * 1.05
    ax.plot([0, lim], [0, lim], color="#999", lw=1, ls="--", label="Perfect calibration")
    ax.plot(rel_market["mean_predicted"], rel_market["observed_rate"], "o-", color="#888", label="Market (odds)")
    ax.plot(rel_model["mean_predicted"], rel_model["observed_rate"], "o-", color="#1f4fd1", label="Model")
    ax.set_xlabel("Predicted win probability")
    ax.set_ylabel("Observed win rate")
    ax.set_title("Calibration on held-out races")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "calibration.png"), dpi=120)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, curve in curves.items():
        ax.plot(curve, label=name, lw=2 if "baseline" in name else 1.5,
                color="#888" if "baseline" in name else None)
    ax.axhline(100, color="#ccc", lw=1)
    ax.set_xlabel("Races (chronological)")
    ax.set_ylabel("Bankroll (units, start 100)")
    ax.set_title("Bankroll on held-out races")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "bankroll.png"), dpi=120)
    plt.close(fig)

    def md(frame):
        cols = list(frame.columns)
        lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
        for _, r in frame.iterrows():
            lines.append("| " + " | ".join(
                f"{v:.4f}" if isinstance(v, float) else str(v) for v in r) + " |")
        return "\n".join(lines)

    bt = table[["name", "bets", "roi", "hit_rate", "max_drawdown_units", "max_drawdown_pct", "final_bankroll"]].copy()
    bt["roi"] = bt["roi"].map(fmt_pct)
    bt["hit_rate"] = bt["hit_rate"].map(lambda v: f"{v:.1%}")
    bt["max_drawdown_units"] = bt["max_drawdown_units"].map(lambda v: f"{v:.1f}")
    bt["max_drawdown_pct"] = bt["max_drawdown_pct"].map(fmt_dd)
    bt["final_bankroll"] = bt["final_bankroll"].map(lambda v: f"{v:.1f}")
    with open(os.path.join(out_dir, "report.md"), "w") as f:
        f.write(f"# Held-out evaluation\n\n{df['race_id'].nunique()} races, {len(df)} runners"
                f" ({df['date'].min()} to {df['date'].max()}).\n\n" if "date" in df else "# Held-out evaluation\n\n")
        f.write("## Probability quality\n\n" + md(scores) + "\n\n")
        f.write("## Betting backtest\n\n" + md(bt) + "\n\n")
        f.write("![Calibration](calibration.png)\n\n![Bankroll](bankroll.png)\n")
    print(f"\nWrote {out_dir}/report.md, calibration.png, bankroll.png")


if __name__ == "__main__":
    main()
