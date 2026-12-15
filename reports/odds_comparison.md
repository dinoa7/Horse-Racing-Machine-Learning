# Model comparison on 637 held-out races

| model | top1_accuracy | brier | log_loss | ece | roi_top_pick | roi_ev_flat | ev_bets | kelly_final_bankroll |
|---|---|---|---|---|---|---|---|---|
| Form model, no odds | 21.4% | 0.0707 | 0.2621 | 0.0120 | -19.8% | -23.0% | 3871 | 0.0 |
| Form model + odds | 25.4% | 0.0691 | 0.2512 | 0.0141 | -21.5% | -15.1% | 3645 | 23.3 |
| Market (odds only) | 28.7% | 0.0675 | 0.2415 | 0.0075 | -12.1% | n/a | 0 | n/a |

ROI columns are flat 1-unit stakes. `roi_top_pick` for the market row is the bet-the-favorite baseline. Kelly is quarter Kelly from a 100-unit bankroll.
