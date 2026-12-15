"""End to end on a small sample: train -> C++ simulator -> evaluate.

The C++ step runs when the simulator binary exists (set MONTE_CARLO_BIN or
build into cpp_simulation/build); otherwise it is skipped.
"""
import json
import os
import shutil
import subprocess
import sys

import pandas as pd
import pytest

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "neural_network"))


def find_binary():
    env = os.environ.get("MONTE_CARLO_BIN")
    if env and os.path.exists(env):
        return env
    for cand in ["cpp_simulation/build/monte_carlo", "cpp_simulation/build/Release/monte_carlo.exe",
                 "cpp_simulation/build/monte_carlo.exe"]:
        path = os.path.join(REPO, cand)
        if os.path.exists(path):
            return path
    return None


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    os.environ.setdefault("MPLBACKEND", "Agg")
    import neural_net_regression as nnr

    out = tmp_path_factory.mktemp("smoke")
    metrics = nnr.main(["--epochs", "2", "--folds", "2", "--sample-races", "200",
                        "--out-dir", str(out), "--no-show"])
    return out, metrics


def test_training_exports_full_races(trained):
    out, metrics = trained
    sim = pd.read_csv(out / "sim_input.csv")
    assert list(sim.columns[:6]) == ["race_id", "horse_id", "predicted_finish_time",
                                     "actual_finish_time", "won", "win_odds"]
    assert sim.groupby("race_id").won.max().eq(1).all()
    assert metrics["split_report"]["races_in_both"] == 0
    sigma = float((out / "residual_sigma.txt").read_text())
    assert sigma > 0
    meta = json.loads((out / "train_metrics.json").read_text())
    assert meta["split"] == "time" and meta["features"] == "form"


def test_simulator_and_evaluation(trained):
    binary = find_binary()
    if binary is None:
        pytest.skip("monte_carlo binary not built")
    out, _ = trained
    res = subprocess.run([binary, "--input", str(out / "sim_input.csv"),
                          "--output", str(out / "sim_output.csv"),
                          "--sigma-file", str(out / "residual_sigma.txt"),
                          "--trials", "2000", "--threads", "2"],
                         capture_output=True, text=True, check=True)
    assert "Top-1 accuracy" in res.stdout
    sys.path.insert(0, os.path.join(REPO, "scripts"))
    import evaluate

    scores, table = evaluate.main(["--sim-output", str(out / "sim_output.csv"),
                                   "--sim-input", str(out / "sim_input.csv"),
                                   "--report-dir", str(out / "report")])
    assert len(table) == 4
    assert (out / "report" / "bankroll.png").exists()


def test_basic_features_still_train(tmp_path):
    """The original six-column, raw finish-time model stays available."""
    import neural_net_regression as nnr

    m = nnr.main(["--features", "basic", "--epochs", "1", "--folds", "2", "--sample-races", "120",
                  "--out-dir", str(tmp_path), "--no-show"])
    assert m["features"] == "basic"
    assert (tmp_path / "sim_input.csv").exists()
