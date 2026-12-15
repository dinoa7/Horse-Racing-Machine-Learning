# Horse Racing Machine Learning

Predicts horse race finish times with a PyTorch neural network, turns those predictions into win probabilities with a multithreaded C++ Monte Carlo simulator, and then checks the result the way a bettor would: calibration against the betting market and an ROI backtest against a bet-the-favorite baseline.

[![CI](https://github.com/dinoa7/Horse-Racing-Machine-Learning/actions/workflows/ci.yml/badge.svg)](https://github.com/dinoa7/Horse-Racing-Machine-Learning/actions/workflows/ci.yml)

## Results on held-out races

Test set: the most recent 637 races (7,953 runners, 2004-10-31 to 2005-08-28). The model never sees these races, or any race from the same days, during training.

| | Basic model | Form model (default) | Market (odds) |
|---|---|---|---|
| Top-1 winner accuracy | 6.9% | **21.4%** | 28.7% |
| Brier score (lower is better) | 0.0750 | **0.0707** | 0.0675 |
| Log loss (lower is better) | 0.2863 | **0.2621** | 0.2415 |
| Expected calibration error | 0.022 | **0.012** | 0.008 |

| Strategy (form model) | Bets | ROI | Hit rate |
|---|---|---|---|
| Bet the favorite, flat 1 unit (baseline) | 637 | -12.1% | 29.4% |
| Model top pick, flat 1 unit | 637 | -19.8% | 21.4% |
| Model +EV selections, flat 1 unit | 3,871 | -23.0% | 4.0% |
| Model +EV selections, quarter Kelly | 3,871 | -24.9% (bankroll lost) | 4.0% |

**The honest reading.** A random pick wins about 8% of the time in a 12.5-runner field. The basic model (draw, rating, weights, age, distance, class) is no better than that: Hong Kong handicapping is designed to make those inputs cancel out. Adding history that is only built from earlier race days (horse form, jockey and trainer strike rates, Elo ratings) triples winner accuracy to 21.4% and brings calibration close to the market's. It still does not beat the market, which wins 28.7% of the time, and every betting strategy loses money after the track's take. The model never sees the odds.

An earlier version of this project reported accuracy from a random row split and could not have measured any of this (see "Evaluation fix" below).

![Calibration](reports/calibration.png)
![Bankroll](reports/bankroll.png)

## Race explorer

An interactive Streamlit app for browsing the held-out races: pick a race, see the model's win probabilities next to the market's, each runner's expected value and finishing position, and the most likely exotic combinations. A second tab shows calibration and the bankroll curves.

```bash
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

It works straight after cloning, using a demo run bundled in `app/demo_data/`. Once you have run the pipeline yourself it switches to your own output in `general_dataset/`. The demo run uses 100,000 trials per race, so its figures differ slightly from the 10,000-trial tables in this README.

![Race explorer](docs/explorer_race.png)
![Overall performance](docs/explorer_overall.png)

## Form features

`horse_ml/features.py` builds 17 history features for every runner, using only races from earlier days. Same-day results are excluded too, since a jockey's fifth ride of the day should not know how the first four went.

- **Horse form:** career starts, win and place rates, average finishing position, last-3 finishing position, last-3 time lost to the field, last-3 lengths behind, days since last run, first-start flag, rating change
- **Jockey and trainer:** experience and win rate, shrunk toward the field average so 1 win from 2 rides is not read as 50%
- **Elo ratings** for horse, jockey and trainer, updated after each race day from every head-to-head result in a race

Each feature is then z-scored within its race, because what matters is how a runner compares with its rivals. The network predicts seconds relative to the field average rather than raw finish time, which removes distance, going and pace from the problem and is all the simulator needs to decide who wins.

The leak test (`tests/test_features.py`) scrambles every result on or after a cutoff day and asserts that no feature on or before that day changes.

`python neural_net_regression.py --features basic` trains the original six-column model for comparison.

## Does the model add anything to the odds?

The default model never sees the odds. `--with-odds` trains a second model that also gets the market's implied win probability, and `scripts/compare_models.py` scores both on the same held-out races next to the market itself.

| 637 held-out races | Top-1 accuracy | Brier | Log loss | ROI, top pick | ROI, +EV bets |
|---|---|---|---|---|---|
| Form model, no odds | 21.4% | 0.0707 | 0.2621 | -19.8% | -23.0% |
| Form model + odds | 25.4% | 0.0691 | 0.2512 | -21.5% | -15.1% |
| Market (odds only) | 28.7% | 0.0675 | 0.2415 | -12.1% (bet the favorite) | n/a |

Giving the model the odds helps it, but it still ends up **worse than simply reading the odds**. So on this data the form features carry no information the market has not already priced in, and passing the odds through a finish-time regression and a Gaussian simulation loses some of what they say. The odds here are final win odds, which is also why the no-odds model stays the default: a model that needs the closing price cannot be used to bet before the price exists.

```bash
python neural_network/neural_net_regression.py --no-show --with-odds --out-dir general_dataset/with_odds
cpp_simulation/build/monte_carlo --input general_dataset/with_odds/sim_input.csv \
    --output general_dataset/with_odds/sim_output.csv --sigma-file general_dataset/with_odds/residual_sigma.txt
python scripts/compare_models.py --report reports/odds_comparison.md
```

## Exotic bets

Because the simulator samples whole races, it can price more than the win bet. Each trial now records the first three finishers, which gives probabilities for the Hong Kong pools that depend on finishing order:

| Bet | Wins when | Top pick hits | Result in model's top 5 | Avg probability given to the actual result | Equal-chance baseline |
|---|---|---|---|---|---|
| Quinella | your two horses finish 1st and 2nd, any order | 8.0% | 27.9% | 0.0281 | 0.0150 |
| Exacta | your two horses finish 1st and 2nd, in order | 4.1% | 16.9% | 0.0142 | 0.0075 |
| Trio | your three horses fill the first three, any order | 4.3% | 13.0% | 0.0104 | 0.0049 |
| Tierce | your three horses finish 1st, 2nd, 3rd in order | 0.5% | 2.5% | 0.0018 | 0.0008 |

Measured on the 634 held-out races with an unambiguous finishing order (3 had dead heats), 10,000 trials each. The model gives the actual result roughly twice the probability that "every combination is equally likely" would. There is no ROI figure for these bets because the dataset's dividend columns for exotic pools were dropped during cleaning; this section measures ranking quality only.

`sim_output.csv` also gains `top2_probability` and `top3_probability` per horse (top 3 is a Place bet). `--exotics PATH` writes the most likely combinations per race:

```bash
./monte_carlo --exotics ../../general_dataset/exotics.csv --exotics-top 5 --trials 100000
```

Tierce has up to 2,184 combinations in a 14-runner field, so use more trials than the default when you care about individual tierce probabilities.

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
| Reported winner accuracy (basic model) | 8.3% (not meaningful) | 7.1% from the network, 6.9% after simulation |
| Simulator Brier / log loss (basic model) | 0.412 / 4.85 | 0.075 / 0.286 |
| ROI | not computed | computed, see above |

The original split is still available for comparison: `python neural_net_regression.py --split random`.

## Project Structure

```
neural_network/       PyTorch model (training, evaluation, export for the simulator)
linear_regression/    Baseline linear regression notebooks
cpp_simulation/       Multithreaded Monte Carlo win-probability simulator (C++17, Catch2 tests)
horse_ml/             Shared Python: leak-free splits, form features, backtest, calibration
app/                  Streamlit race explorer and a bundled demo run
scripts/              evaluate.py (backtest + calibration), compare_models.py (with-odds vs no-odds),
                      download_data.py (rebuild data from Kaggle)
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
- `sim_input.csv` — one row per horse in the held-out races. With the default form features, the two time columns are seconds relative to the field average
- `residual_sigma.txt` — within-race residual std dev (seconds) from out-of-fold training predictions
- `train_metrics.json` — split report, CV error, test RMSE, winner accuracy

Useful options: `--features basic` (original six-column model), `--epochs N`, `--split random` (original split), `--no-show` (skip plot windows), `--sample-races N` (quick run on N races). `python neural_net_regression.py --help` lists them all.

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
| `--exotics PATH` | *(off)* | Also write the most likely quinella, exacta, trio and tierce combinations per race |
| `--exotics-top N` | `5` | Combinations kept per race and bet type |

Races are simulated in parallel with `std::thread`. Each race has its own RNG seeded from the seed and the race index, so results are reproducible regardless of thread count. Measured on 4 cores, 637 races at 200,000 trials each, recording the first three finishers: 38.4 s on 1 thread, 9.6 s on 4.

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
