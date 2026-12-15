# Held-out evaluation

637 races, 7953 runners (2004-10-31 to 2005-08-28).

## Probability quality

| source | races | top1_accuracy | brier | log_loss | ece |
|---|---|---|---|---|---|
| Model (simulator) | 637 | 0.0691 | 0.0750 | 0.2863 | 0.0224 |
| Market (odds) | 637 | 0.2873 | 0.0675 | 0.2415 | 0.0075 |

## Betting backtest

| name | bets | roi | hit_rate | max_drawdown_units | max_drawdown_pct | final_bankroll |
|---|---|---|---|---|---|---|
| Favorite, flat 1u (baseline) | 637 | -12.1% | 29.4% | 80.0 | n/a | 22.7 |
| Model top pick, flat 1u | 637 | -18.9% | 6.8% | 166.2 | n/a | -20.5 |
| Model +EV (edge>0%), flat 1u | 4341 | -26.8% | 3.2% | 1172.1 | n/a | -1063.1 |
| Model +EV, 0.25 Kelly | 4341 | -81.3% | 3.2% | 100.0 | 100.0% | 0.0 |

![Calibration](calibration.png)

![Bankroll](bankroll.png)
