# Held-out evaluation

637 races, 7953 runners (2004-10-31 to 2005-08-28).

## Probability quality

| source | races | top1_accuracy | brier | log_loss | ece |
|---|---|---|---|---|---|
| Model (simulator) | 637 | 0.2135 | 0.0707 | 0.2621 | 0.0120 |
| Market (odds) | 637 | 0.2873 | 0.0675 | 0.2415 | 0.0075 |

## Betting backtest

| name | bets | roi | hit_rate | max_drawdown_units | max_drawdown_pct | final_bankroll |
|---|---|---|---|---|---|---|
| Favorite, flat 1u (baseline) | 637 | -12.1% | 29.4% | 80.0 | n/a | 22.7 |
| Model top pick, flat 1u | 637 | -19.8% | 21.4% | 130.7 | n/a | -26.0 |
| Model +EV (edge>0%), flat 1u | 3871 | -23.0% | 4.0% | 896.1 | n/a | -788.5 |
| Model +EV, 0.25 Kelly | 3871 | -24.9% | 4.0% | 117.7 | 100.0% | 0.0 |

![Calibration](calibration.png)

![Bankroll](bankroll.png)
