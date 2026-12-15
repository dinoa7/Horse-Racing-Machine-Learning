"""Race explorer: browse held-out races and see what the model thought against the market.

    pip install -r requirements.txt streamlit
    streamlit run app/streamlit_app.py

Reads your own pipeline output from general_dataset/ when it exists, otherwise
the demo run bundled in app/demo_data/.
"""
import os
import sys

import altair as alt
import pandas as pd
import streamlit as st

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)
from horse_ml.backtest import run_backtest  # noqa: E402
from horse_ml.calibration import reliability_table, score  # noqa: E402
from horse_ml.explorer import (  # noqa: E402
    find_data_dir, headline, load_exotics, load_runs, race_card, race_exotics, race_index,
)

st.set_page_config(page_title="Horse Racing ML: race explorer", layout="wide")


@st.cache_data
def get_data(data_dir: str, _mtime: float):
    return load_runs(data_dir), load_exotics(data_dir)


data_dir, is_demo = find_data_dir()
runs, exotics = get_data(data_dir, os.path.getmtime(os.path.join(data_dir, "sim_output.csv")))
index = race_index(runs)
head = headline(runs)

st.title("Horse racing: model vs market")
st.caption(
    f"{head['races']} held-out Hong Kong races, {head['first_date']} to {head['last_date']}. "
    "The model never saw these races or their odds. "
    + ("Showing the bundled demo run." if is_demo else "Showing your latest pipeline run.")
)

c1, c2, c3 = st.columns(3)
c1.metric("Model picks the winner", f"{head['model_top1']:.1%}")
c2.metric("Favorite wins", f"{head['favorite_top1']:.1%}")
c3.metric("Random pick", f"{head['races'] / head['runners']:.1%}")

tab_race, tab_overall = st.tabs(["Race explorer", "Overall performance"])

with tab_race:
    left, right = st.columns([1, 3])
    with left:
        only = st.radio("Show races where", ["All", "Model was right", "Model beat the favorite"], key="filter")
        shown = index
        if only == "Model was right":
            shown = index[index["model_pick_won"]]
        elif only == "Model beat the favorite":
            shown = index[index["model_pick_won"] & ~index["favorite_won"]]
        by_label = {
            f"{r.date}  race {r.race_id}  ({r.runners} runners)": int(r.race_id) for r in shown.itertuples()
        }
        picked = st.selectbox(f"Race ({len(shown)})", list(by_label), key="race")
        race_id = by_label.get(picked)

    with right:
        if race_id is None:
            st.info("No races match this filter.")
        else:
            card = race_card(runs, race_id)
            row = index[index["race_id"] == race_id].iloc[0]
            verdict = "won" if row["model_pick_won"] else "lost"
            st.subheader(f"Race {race_id}: model's pick, horse {row['model_pick']}, {verdict}")

            long = card.melt(id_vars="Horse", value_vars=["Model win %", "Market win %"],
                             var_name="Source", value_name="Win probability (%)")
            chart = (
                alt.Chart(long)
                .mark_bar()
                .encode(
                    x=alt.X("Horse:N", sort=list(card["Horse"]), title="Horse (most likely first)"),
                    xOffset="Source:N",
                    y="Win probability (%):Q",
                    color=alt.Color("Source:N", scale=alt.Scale(
                        domain=["Model win %", "Market win %"], range=["#1f4fd1", "#9aa0a6"])),
                    tooltip=["Horse", "Source", alt.Tooltip("Win probability (%):Q", format=".1f")],
                )
                .properties(height=280)
            )
            st.altair_chart(chart, width="stretch")

            st.dataframe(
                card, hide_index=True, width="stretch", height=38 + 35 * len(card),
                column_config={
                    "Model win %": st.column_config.NumberColumn(format="%.1f"),
                    "Market win %": st.column_config.NumberColumn(format="%.1f"),
                    "Odds": st.column_config.NumberColumn(format="%.1f"),
                    "Model fair odds": st.column_config.NumberColumn(format="%.1f"),
                    "Expected value": st.column_config.NumberColumn(
                        format="%+.2f", help="Profit per unit staked if the model were right. Above 0 is a bet."),
                    "Model top-3 %": st.column_config.NumberColumn(format="%.1f"),
                    "Finished": st.column_config.NumberColumn(format="%d"),
                },
            )

            ex = race_exotics(exotics, race_id)
            if len(ex):
                st.markdown("**Most likely exotic combinations**")
                cols = st.columns(4)
                for col, bet in zip(cols, ["Quinella", "Exacta", "Trio", "Tierce"]):
                    col.caption(bet)
                    col.dataframe(ex[ex["Bet"] == bet].drop(columns="Bet"), hide_index=True,
                                  column_config={"Model %": st.column_config.NumberColumn(format="%.2f")})
            else:
                st.caption("Run the simulator with --exotics to see exotic bet combinations here.")

with tab_overall:
    st.markdown(
        "The model is a real predictor (well above a random pick) and it does **not** beat the market. "
        "Every strategy below loses money after the track's take."
    )
    scores = pd.DataFrame([score(runs, "win_probability"), score(runs, "market_probability")])
    scores["source"] = ["Model", "Market (odds)"]
    st.dataframe(
        scores.rename(columns={"source": "Source", "races": "Races", "top1_accuracy": "Top-1 accuracy",
                               "brier": "Brier", "log_loss": "Log loss"}),
        hide_index=True,
        column_config={"Top-1 accuracy": st.column_config.NumberColumn(format="percent")},
    )

    a, b = st.columns(2)
    with a:
        st.markdown("**Calibration**")
        rel = pd.concat([
            reliability_table(runs, "win_probability").assign(Source="Model"),
            reliability_table(runs, "market_probability").assign(Source="Market (odds)"),
        ])
        lim = float(max(rel["mean_predicted"].max(), rel["observed_rate"].max())) * 1.05
        diag = alt.Chart(pd.DataFrame({"x": [0, lim], "y": [0, lim]})).mark_line(
            strokeDash=[4, 4], color="#bbb").encode(x="x:Q", y="y:Q")
        pts = alt.Chart(rel).mark_line(point=True).encode(
            x=alt.X("mean_predicted:Q", title="Predicted win probability"),
            y=alt.Y("observed_rate:Q", title="Observed win rate"),
            color=alt.Color("Source:N", scale=alt.Scale(
                domain=["Model", "Market (odds)"], range=["#1f4fd1", "#9aa0a6"])),
        )
        st.altair_chart(diag + pts, width="stretch")
    with b:
        st.markdown("**Bankroll, races in date order (start 100 units)**")
        table, curves = run_backtest(runs)
        curve_df = pd.concat([
            pd.DataFrame({"Race": range(len(c)), "Bankroll": c, "Strategy": name}) for name, c in curves.items()
        ])
        st.altair_chart(
            alt.Chart(curve_df).mark_line().encode(
                x="Race:Q", y="Bankroll:Q", color=alt.Color("Strategy:N", legend=alt.Legend(orient="bottom", columns=2, labelLimit=320)),
            ),
            width="stretch",
        )
    st.dataframe(
        table[["name", "bets", "roi", "hit_rate", "final_bankroll"]].rename(columns={
            "name": "Strategy", "bets": "Bets", "roi": "ROI", "hit_rate": "Hit rate",
            "final_bankroll": "Final bankroll"}),
        hide_index=True,
        column_config={"ROI": st.column_config.NumberColumn(format="percent"),
                       "Hit rate": st.column_config.NumberColumn(format="percent"),
                       "Final bankroll": st.column_config.NumberColumn(format="%.1f")},
    )
