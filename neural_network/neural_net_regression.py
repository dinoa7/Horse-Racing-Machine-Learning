"""
Python Version: 3.13.1

Train the finish-time regressor and export inputs for the C++ Monte Carlo simulator.

    cd neural_network
    python neural_net_regression.py                 # same command as before
    python neural_net_regression.py --help          # options

Changes from the first version (see README "Evaluation fix"):
  * The test set is the latest 10% of races, kept whole (--split time). The old
    random row split (--split random) left ~1.7 runners per test race, so the
    winner was missing from 87% of test races and "accuracy" was not meaningful.
  * Cross-validation uses GroupKFold on race_id so no race is in two folds.
  * The simulator's sigma comes from out-of-fold training residuals, not from
    the test set, and is measured within each race (race-wide pace shifts do
    not change who wins).
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
#Pytorch
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torch import optim
#SkLearn
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler
#Matplot
import matplotlib.pyplot as plt
#other
from tqdm import tqdm

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, REPO)
sys.path.insert(1, os.path.join(REPO, "linear_regression"))
from linear_regression_QOL import plot_predicted_vs_actual  # noqa: E402
from horse_ml.features import add_form_features, form_feature_matrix  # noqa: E402
from horse_ml.data import (  # noqa: E402
    feature_matrix, load_races, random_row_split, sample_races, split_report, time_race_split, TARGET,
)


#************************ MODEL DEFINITION************************
class NeuralNet(nn.Module):
    def __init__(self, features):
        super(NeuralNet, self).__init__()
        self.mlayers = nn.Sequential(
            nn.Linear(features, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(),
            nn.Linear(16, 8),
            nn.Dropout(0.2),
            nn.Linear(8, 1)
        )

    def forward(self, x):
        x = self.mlayers(x)
        return x.view(-1)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", default=os.path.join(HERE, "cleaned_race_data.csv"))
    p.add_argument("--out-dir", default=os.path.join(REPO, "general_dataset"),
                   help="where sim_input.csv, residual_sigma.txt and train_metrics.json go")
    p.add_argument("--split", choices=["time", "random"], default="time",
                   help="time = latest races held out whole (default); random = original row split")
    p.add_argument("--features", choices=["form", "basic"], default="form",
                   help="form = race-relative inputs plus horse/jockey/trainer history and Elo, predicting "
                        "seconds relative to the field average (default); basic = the original six "
                        "columns predicting raw finish time")
    p.add_argument("--with-odds", action="store_true",
                   help="also feed the market's implied win probability to the model (needs --features form). "
                        "Off by default so the model stays independent of the market")
    p.add_argument("--test-frac", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=512)
    p.add_argument("--lr", type=float, default=0.001)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sample-races", type=int, default=0, help="use only N whole races (smoke tests)")
    p.add_argument("--no-show", action="store_true", help="do not open plot windows")
    return p.parse_args(argv)


def train_one(model, loader, val_loader, epochs, lr, device, desc):
    loss_fn = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
    t_hist, v_hist = [], []
    pbar = tqdm(range(epochs), desc=desc, unit="epoch")
    for _ in pbar:
        model.train()
        total = 0.0
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            optimizer.zero_grad()
            loss = loss_fn(model(data), target)
            total += loss.item() * data.size(0)
            loss.backward()
            optimizer.step()
        t_loss = total / len(loader.dataset)
        t_hist.append(t_loss)
        if val_loader is not None:
            v_loss = evaluate_mse(model, val_loader, device)
            v_hist.append(v_loss)
            scheduler.step(v_loss)
            pbar.set_postfix(train_mse=f"{t_loss:.4f}", val_mse=f"{v_loss:.4f}")
        else:
            scheduler.step(t_loss)
            pbar.set_postfix(train_mse=f"{t_loss:.4f}")
    return t_hist, v_hist


def evaluate_mse(model, loader, device):
    model.eval()
    total = 0.0
    with torch.no_grad():
        for data, target in loader:
            data, target = data.to(device), target.to(device)
            total += nn.functional.mse_loss(model(data), target, reduction="sum").item()
    return total / len(loader.dataset)


def predict(model, x, device):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(x, dtype=torch.float32).to(device)).cpu().numpy()


def to_loader(x, y, batch_size, shuffle):
    ds = TensorDataset(torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32))
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, pin_memory=torch.cuda.is_available())


def winner_accuracy(frame, pred_col):
    """Share of races where the fastest predicted runner actually won."""
    idx = frame.groupby("race_id")[pred_col].idxmin()
    return float((frame.loc[idx, "won"] == 1).mean())


def main(argv=None):
    args = parse_args(argv)
    if args.with_odds and args.features != "form":
        raise SystemExit("--with-odds needs --features form")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ##************************Data Grab************************
    races = load_races(args.data)
    if args.features == "form":
        # History is built on the full table before any sampling or splitting.
        # Each row only uses races from earlier days, so this cannot leak.
        races = add_form_features(races)
    if args.sample_races:
        races = sample_races(races, args.sample_races, seed=args.seed)

    #************************Data Split************************
    if args.split == "time":
        train_df, test_df = time_race_split(races, args.test_frac)
    else:
        train_df, test_df = random_row_split(races, args.test_frac, seed=args.seed)
    report = split_report(train_df, test_df)
    print("Split:", json.dumps(report, indent=2))

    if args.features == "form":
        x_train_df = form_feature_matrix(train_df, args.with_odds)
        x_test_df = form_feature_matrix(test_df, args.with_odds)
        # Target: seconds slower (+) or faster (-) than the field average. Who
        # wins depends only on this, and it removes distance, going and pace.
        y_train, y_test = train_df["time_dev"].to_numpy(), test_df["time_dev"].to_numpy()
        unit = "s relative to field average"
    else:
        x_train_df, x_test_df = feature_matrix(train_df), feature_matrix(test_df)
        y_train, y_test = train_df[TARGET].to_numpy(), test_df[TARGET].to_numpy()
        unit = "s"
    print(f"Features: {args.features}{' + market odds' if args.with_odds else ''} ({x_train_df.shape[1]} columns), target in {unit}")

    #************************Race-grouped cross-validation************************
    # GroupKFold keeps every race inside one fold. Out-of-fold predictions give
    # an honest residual sigma for the simulator without touching the test set.
    gkf = GroupKFold(n_splits=args.folds)
    oof_pred = np.zeros(len(train_df))
    hist_trn_mse, hist_val_mse, fold_mse = [], [], []
    print(args.epochs, " epochs:")
    for i, (tr_idx, va_idx) in enumerate(gkf.split(x_train_df, y_train, groups=train_df["race_id"])):
        scaler = StandardScaler().fit(x_train_df.values[tr_idx])
        x_tr = scaler.transform(x_train_df.values[tr_idx])
        x_va = scaler.transform(x_train_df.values[va_idx])
        model = NeuralNet(x_tr.shape[1]).to(device)
        t_hist, v_hist = train_one(
            model,
            to_loader(x_tr, y_train[tr_idx], args.batch_size, True),
            to_loader(x_va, y_train[va_idx], args.batch_size, False),
            args.epochs, args.lr, device, f"Fold {i+1}/{args.folds}",
        )
        oof_pred[va_idx] = predict(model, x_va, device)
        fold_mse.append(v_hist[-1])
        print(f"   val mse: {v_hist[-1]:.4f}")
        hist_trn_mse.append(t_hist)
        hist_val_mse.append(v_hist)

    #************************LOSS Curve************************
    plt.figure()
    plt.xlabel("epoch")
    plt.ylabel("Loss")
    plt.plot(np.mean(hist_trn_mse, axis=0), label='train_loss')
    plt.plot(np.mean(hist_val_mse, axis=0), label='val_loss')
    plt.title("Learning Curve")
    plt.legend()
    if not args.no_show:
        plt.show()
    plt.close("all")

    #************************Final model trained on ALL training data************************
    final_scaler = StandardScaler().fit(x_train_df.values)
    final_model = NeuralNet(x_train_df.shape[1]).to(device)
    print("\nTraining final model on full training set...")
    train_one(final_model, to_loader(final_scaler.transform(x_train_df.values), y_train, args.batch_size, True),
              None, args.epochs, args.lr, device, "Final model")

    #************************Model Test Phase************************
    y_preds = predict(final_model, final_scaler.transform(x_test_df.values), device)
    test_out = test_df[["race_id", "horse_id", "won", "win_odds", "date", "result"]].copy()
    test_out["predicted_finish_time"] = y_preds
    test_out["actual_finish_time"] = y_test

    #************************Accuracy************************
    acc = winner_accuracy(test_out, "predicted_finish_time")
    fav = test_out.loc[test_out.groupby("race_id")["win_odds"].idxmin(), "won"].eq(1).mean()
    n_races = test_out["race_id"].nunique()
    test_rmse = float(np.sqrt(np.mean((y_preds - y_test) ** 2)))
    print(f"Test RMSE: {test_rmse:.4f} s")
    print(f"Prediction Accuracy: {acc:.4f} ({int(round(acc * n_races))} correct out of {n_races} races)")
    print(f"Bet-the-favorite accuracy on the same races: {fav:.4f}")

    #************************More Plot************************
    if not args.no_show:
        plot_predicted_vs_actual(y_test, y_preds)
    plt.close("all")

    #************************Residual sigma for the simulator************************
    oof = train_df[["race_id"]].assign(res=oof_pred - y_train)
    sigma_global = float(oof["res"].std())
    sigma_within = float((oof["res"] - oof.groupby("race_id")["res"].transform("mean")).std())
    print(f"Residual sigma (out-of-fold, all rows): {sigma_global:.4f} s")
    print(f"Residual sigma (out-of-fold, within race, used by simulator): {sigma_within:.4f} s")

    #************************Export for C++ Monte Carlo simulation************************
    os.makedirs(args.out_dir, exist_ok=True)
    sim_input = test_out[["race_id", "horse_id", "predicted_finish_time", "actual_finish_time",
                          "won", "win_odds", "date", "result"]]
    sim_input.to_csv(os.path.join(args.out_dir, "sim_input.csv"), index=False)
    with open(os.path.join(args.out_dir, "residual_sigma.txt"), "w") as f:
        f.write(str(sigma_within))
    metrics = {
        "split": args.split, "features": args.features, "with_odds": args.with_odds, "epochs": args.epochs, "split_report": report,
        "cv_val_mse_mean": float(np.mean(fold_mse)), "test_rmse": test_rmse,
        "winner_accuracy": acc, "favorite_accuracy": float(fav),
        "sigma_global": sigma_global, "sigma_within_race": sigma_within,
    }
    with open(os.path.join(args.out_dir, "train_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Exported sim_input.csv and residual_sigma.txt to {args.out_dir}")
    return metrics


if __name__ == "__main__":
    main()
