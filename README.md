# Horse Racing Machine Learning

Predicts horse race finish times with a PyTorch neural network, turns those predictions into win probabilities with a multithreaded C++ Monte Carlo simulator, and then checks the result the way a bettor would: calibration against the betting market and an ROI backtest against a bet-the-favorite baseline.

[![CI](https://github.com/dinoa7/Horse-Racing-Machine-Learning/actions/workflows/ci.yml/badge.svg)](https://github.com/dinoa7/Horse-Racing-Machine-Learning/actions/workflows/ci.yml)

## Results on held-out races

Test set: the most recent 637 races (7,953 runners, 2004-10-31 to 2005-08-28). The model never sees these races, or any race from the same days, during training.

| | Model | Market (odds) |
|---|---|---|
| Top-1 winner accuracy | 6.9% | 28.7% |
| Brier score (lower is better) | 0.0750 | 0.0675 |
| Log loss (lower is better) | 0.2863 | 0.2415 |
| Expected calibration error | 0.022 | 0.008 |

| Strategy | Bets | ROI | Hit rate |
|---|---|---|---|
| Bet the favorite, flat 1 unit (baseline) | 637 | -12.1% | 29.4% |
| Model top pick, flat 1 unit | 637 | -18.9% | 6.8% |
| Model +EV selections, flat 1 unit | 4,341 | -26.8% | 3.2% |
| Model +EV selections, quarter Kelly | 4,341 | -81.3% (bankroll lost) | 3.2% |

**The honest reading: this model does not beat the market, and it is no better than picking a runner at random** (a random pick wins about 8% of the time in a 12.5-runner field). Its inputs are the handicap basics (draw, rating, weights, age, distance, class), and Hong Kong handicapping is designed to make those cancel out. The betting market prices in form, jockey, trainer and pace, which this model does not see. The +EV filter mostly selects long shots the model overrates, which is why Kelly staking loses the bankroll.

That negative result is the point of this pipeline. An earlier version of this project reported accuracy from a random row split and could not have detected any of this (see "Evaluation fix" below).

![Calibration](reports/calibration.png)
![Bankroll](reports/bankroll.png)

## Evaluation fix

The first version split the data by row at random (`train_test_split` on runners, plain `KFold`). Measured on this dataset, that split:

- put every one of its 4,648 test races in the training set as well
- left each test race with 1.7 of its 12.5 runners on average
- kept the actual winner in only 13% of test races, so "did we pick the winner" was mostly unanswerable
- took the simulator's noise level (sigma) from the test set itself

Now:

- **Split by race and by time.** The latest 10% of races are the test set, whole races and whole race days (`horse_ml/data.py`).
- **Race-grouped cross-validation.** `GroupKFold` on `race_id`, so no race is in two folds.
- **Sigma from training data only.** The simulator's sigma is the within-race spread of out-of-fold residuals. Within-race is the right quantity because a race-wide pace error moves every runner together and does not change who wins.
- **A real backtest.** ROI, hit rate and drawdown for flat stakes and fractional Kelly, settled in date order, against bet-the-favorite.
- **Calibration.** Brier, log loss, ECE and a reliability curve, for the model and for the market.

| | Before (random rows) | After (latest races held out) |
|---|---|---|
| Test races | 4,648 partial races | 637 complete races |
| Runners per test race | 1.7 | 12.5 |
| Test races that also appear in training | 4,648 | 0 |
| Reported winner accuracy | 8.3% (not meaningful) | 7.1% from the network, 6.9% after simulation |
| Simulator Brier / log loss | 0.412 / 4.85 | 0.075 / 0.286 |
| ROI | not computed | computed, see above |

The original split is still available for comparison: `python neural_net_regression.py --split random`.

## Project Structure

```
neural_network/       PyTorch model (training, evaluation, export for the simulator)
linear_regression/    Baseline linear regression notebooks
cpp_simulation/       Multithreaded Monte Carlo win-probability simulator (C++17, Catch2 tests)
horse_ml/             Shared Python: leak-free splits, backtest, calibration
scripts/              evaluate.py (backtest + calibration), download_data.py (rebuild data from Kaggle)
tests/                pytest unit tests and an end-to-end smoke test
reports/              Latest calibration and bankroll charts
general_dataset/      Cleaned CSV data and model output files
```

## Dataset

Source: [Horse Racing in HK](https://www.kaggle.com/datasets/gdaley/hkracing) on Kaggle (`runs.csv` and `races.csv`, 6,348 races from 1997 to 2005). `python scripts/download_data.py` rebuilds `cleaned_race_data.csv` from it, and `--check` compares the rebuild with the committed copy.

`train_data.csv`, `val_data.csv` and `test_data.csv` below are from the original row-level split. They are kept for reference and are no longer read by the pipeline, which splits `cleaned_race_data.csv` by race at run time.

**general_dataset/**
`cleaned_race_data.csv` — All major features, combining data from `runs.csv` and `races.csv`.

**train_data/**
`train_data.csv` — 70% of the data used for training.

**val_data/**
`val_data.csv` — 15% of the data used for validation.

**test_data/**
`test_data.csv` — 15% of the data used for testing.

### Columns discarded during cleaning

```python
columns_discarded = [
    'time1_y', 'time2_y', 'time3_y', 'time4_y', 'time5_y', 'time6_y', 'time7',
    'place_combination1', 'place_combination2', 'place_combination3', 'place_combination4',
    'place_dividend1', 'place_dividend2', 'place_dividend3', 'place_dividend4',
    'win_combination1', 'win_combination2', 'win_dividend1', 'win_dividend2',
    'position_sec1', 'position_sec2', 'position_sec3', 'position_sec4', 'position_sec5', 'position_sec6',
    'behind_sec1', 'behind_sec2', 'behind_sec3', 'behind_sec4', 'behind_sec5', 'behind_sec6',
    'horse_no',
    'race_no', 'config',
    'sec_time1', 'sec_time2', 'sec_time3',
    'sec_time4', 'sec_time5', 'sec_time6', 'sec_time7',
    'prize',
    'time1_x', 'time2_x', 'time3_x', 'time4_x', 'time5_x', 'time6_x',
    'place_odds'
]
```

## Typical Workflow

1. Train the Python model to generate simulator input data
2. Build and run the C++ simulator to get win probabilities
3. Evaluate: calibration and betting backtest

On Linux, macOS or Git Bash, `./run_pipeline.sh` runs all of it. The steps below do the same by hand.

---

## Step 1 — Install Python dependencies

```bash
pip install -r requirements.txt
# or: pip install torch pandas numpy scikit-learn matplotlib tqdm pytest
```

## Step 2 — Train the model

```bash
cd neural_network
python neural_net_regression.py
```

Takes about 8 to 10 minutes on a 4-core CPU. Writes to `general_dataset/`:
- `sim_input.csv` — one row per horse in the held-out races
- `residual_sigma.txt` — within-race residual std dev (seconds) from out-of-fold training predictions
- `train_metrics.json` — split report, CV error, test RMSE, winner accuracy

Useful options: `--epochs N`, `--split random` (original split), `--no-show` (skip plot windows), `--sample-races N` (quick run on N races). `python neural_net_regression.py --help` lists them all.

The notebooks (`neural_net_regression.ipynb`, `linear_regression/linear_regression.ipynb`) can be run interactively in Jupyter. They are unchanged exploratory work and still use the original row split, so treat their accuracy numbers as historical.

## Step 3 — Build the C++ simulator

Requires CMake 3.16+ and a C++17 compiler. Catch2 is downloaded automatically on first build.

```powershell
cd cpp_simulation
mkdir build; cd build
cmake ..
cmake --build . --config Release
```

## Step 4 — Run the simulator

```powershell
# Windows (from cpp_simulation/build/)
./monte_carlo.exe

# With options
./monte_carlo.exe --trials 50000 --seed 99 --sigma 1.2 --threads 8
```

### CLI options

| Option | Default | Description |
|---|---|---|
| `--input PATH` | `../../general_dataset/sim_input.csv` | Input CSV from Python |
| `--output PATH` | `../../general_dataset/sim_output.csv` | Output CSV |
| `--sigma FLOAT` | *(read from file)* | Residual std dev in seconds |
| `--sigma-file PATH` | `../../general_dataset/residual_sigma.txt` | File produced by Python script |
| `--trials N` | `10000` | Monte Carlo trials per race |
| `--seed N` | `42` | RNG seed |
| `--threads N` | `0` (all cores) | Worker threads. Output is identical for any N |

Races are simulated in parallel with `std::thread`. Each race has its own RNG seeded from the seed and the race index, so results are reproducible regardless of thread count. Measured on 4 cores, 637 races at 200,000 trials each: 25.9 s on 1 thread, 12.9 s on 2, 6.5 s on 4.

## Step 5 — Evaluate (calibration + backtest)

```bash
# From the repo root
python scripts/evaluate.py --report-dir reports
```

Prints the probability scores, a reliability table and the strategy table, and writes `reports/report.md`, `calibration.png` and `bankroll.png`. Options: `--edge 0.05` (only bet when expected value exceeds 5%), `--kelly 0.25` (Kelly fraction).

## Running tests

```powershell
# From cpp_simulation/build/
ctest --output-on-failure

# Verbose output
./run_tests.exe -v
```

Python tests (from the repo root):

```bash
python -m pytest
```

The end-to-end smoke test trains on 200 races for 2 epochs, runs the simulator if it has been built in `cpp_simulation/build`, and runs the evaluation. GitHub Actions runs both suites on every push and pull request.
