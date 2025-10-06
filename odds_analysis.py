#!/usr/bin/env python3
"""
odds_analysis.py

Analyzes "opening_odds" as a predictor of whether the fighter wins (winner=1) or not,
based on the file 'cumulative_odds.csv' in the same folder.

Outputs:
 - model_data/odds_data.txt   (text summary of results)
 - model_data/odds_data.png   (bar chart of AUC by scenario)
"""

import os
import sys
import logging
import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import accuracy_score, roc_auc_score

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)


def ensure_model_data_folder():
    """Make sure there's a 'model_data' folder to hold the output files."""
    if not os.path.exists("model_data"):
        os.makedirs("model_data")


def load_data():
    """
    Load the odds data from 'cumulative_odds.csv' in the current folder.
    Expected columns:
      fighter,date,opponent,opening_odds,opponent_opening_odds,
      opening_probability,opponent_opening_probability,winner
    """
    csv_path = "cumulative_odds.csv"
    if not os.path.exists(csv_path):
        print(f"File not found: {csv_path}")
        sys.exit(1)

    df = pd.read_csv(
        csv_path,
        parse_dates=["date"],  # 'date' is parsed as a datetime
        dtype={
            "fighter": str,
            "opponent": str,
            "opening_odds": float,
            "opponent_opening_odds": float,
            "opening_probability": float,
            "opponent_opening_probability": float,
            "winner": int
        },
    )
    # Basic cleaning
    df["fighter"] = df["fighter"].str.lower().str.strip()
    df["opponent"] = df["opponent"].str.lower().str.strip()
    return df


def compute_fight_counts(df):
    """
    Count how many total times each fighter appears in df (which is how many fights for them).
    Returns a dict: {fighter_name -> fight_count}
    """
    fight_counts = df["fighter"].value_counts().to_dict()
    return fight_counts


def scenario_label(min_f):
    """
    Given min_f (the minimum of the fighter's fight_count and opponent's fight_count),
    return a scenario label: "3to5", "5to7", "7to10", "over10", or "under3".
    We'll also treat "≥3" by a filter, not a label.
    """
    if min_f >= 10:
        return "over10"
    elif min_f >= 7:
        return "7to10"
    elif min_f >= 5:
        return "5to7"
    elif min_f >= 3:
        return "3to5"
    else:
        return "under3"


def compute_predictions_and_metrics(prob_series, winner_series):
    """
    - If 'opening_probability' >= 0.5 => predict fighter wins (label=1), else label=0.
    - Return (accuracy, auc).
    - If winner_series is all 0 or all 1, AUC can't be computed => we default to 0.5.
    """
    pred_labels = (prob_series >= 0.5).astype(int)
    acc = accuracy_score(winner_series, pred_labels)

    unique_labels = winner_series.nunique()
    if unique_labels < 2:
        auc_val = 0.5  # can't compute properly if only one label
    else:
        auc_val = roc_auc_score(winner_series, prob_series)
    return acc, auc_val


def binning_analysis(prob_series, winner_series):
    """
    Bin the probabilities into intervals:
      [0.0-0.1), [0.1-0.2), ..., [0.9-1.0].
    Return a list of (low, high, total_count, wins_in_bin, pct_win).
    """
    bins = np.arange(0.0, 1.1, 0.1)
    bin_results = []
    for i in range(len(bins) - 1):
        low = bins[i]
        high = bins[i + 1]
        mask = (prob_series >= low) & (prob_series < high)
        total = mask.sum()
        if total > 0:
            wins = winner_series[mask].sum()
            pct = 100.0 * wins / total
        else:
            wins = 0
            pct = math.nan
        bin_results.append((low, high, total, wins, pct))
    return bin_results


def main():
    ensure_model_data_folder()

    # 1) Load data
    df = load_data()

    # 2) Compute fight counts
    fight_counts = compute_fight_counts(df)

    # 3) For each row, compute min_f = min(fighter_fcount, opponent_fcount),
    #    then scenario_label (3to5,5to7,7to10,over10,under3)
    df["fighter_fcount"] = df["fighter"].apply(lambda x: fight_counts.get(x, 0))
    df["opponent_fcount"] = df["opponent"].apply(lambda x: fight_counts.get(x, 0))
    df["min_f"] = df[["fighter_fcount","opponent_fcount"]].min(axis=1)
    df["scenario"] = df["min_f"].apply(scenario_label)

    # We'll define subsets:
    subsets = {
        "All data": df,  # no filter
        "≥3 fights (both)": df[df["min_f"] >= 3],
        "3to5": df[df["scenario"] == "3to5"],
        "5to7": df[df["scenario"] == "5to7"],
        "7to10": df[df["scenario"] == "7to10"],
        "over10": df[df["scenario"] == "over10"],
    }

    # We'll gather results for output + for a bar chart
    scenario_results = []

    for subset_name, subset_df in subsets.items():
        if subset_df.empty:
            # no data => AUC=0.5, accuracy=0.0, count=0
            scenario_results.append((subset_name, 0.0, 0.5, 0))
            continue

        # Probability from "opening_probability"
        prob_series = subset_df["opening_probability"]
        win_series = subset_df["winner"]
        acc, auc_val = compute_predictions_and_metrics(prob_series, win_series)
        scenario_results.append((subset_name, acc, auc_val, len(subset_df)))

    # Binning for each scenario
    binning_dict = {}
    for subset_name, subset_df in subsets.items():
        if subset_df.empty:
            binning_dict[subset_name] = []
            continue
        prob_series = subset_df["opening_probability"]
        win_series = subset_df["winner"]
        bins_info = binning_analysis(prob_series, win_series)
        binning_dict[subset_name] = bins_info

    # Write text results => "model_data/odds_data.txt"
    out_path = "model_data/odds_data.txt"
    with open(out_path, "w") as f:
        f.write("Odds Analysis Results\n\n")

        f.write("Scenario usage and performance:\n")
        for (sub_name, acc_val, auc_val, cnt) in scenario_results:
            f.write(f"\nScenario: {sub_name}\n")
            f.write(f"Used {cnt} times.\n")
            f.write(f"Accuracy: {acc_val:.4f}\n")
            f.write(f"AUC: {auc_val:.4f}\n")

        f.write("\nBinning results:\n")
        for sub_name, bins_info in binning_dict.items():
            f.write(f"\nBinning results ({sub_name}):\n")
            if not bins_info:
                f.write("No data.\n")
                continue
            for (low, high, total, wins, pct) in bins_info:
                if total > 0:
                    f.write(f"Bin {low:.1f}-{high:.1f}: {pct:.2f}% wins ({wins}/{total})\n")
                else:
                    f.write(f"Bin {low:.1f}-{high:.1f}: No data\n")

    print(f"Text results saved to {out_path}")

    # Create a bar chart of AUC for each scenario
    scenario_names = [r[0] for r in scenario_results]
    scenario_aucs  = [r[2] for r in scenario_results]

    plt.figure(figsize=(8,6))
    x_vals = np.arange(len(scenario_names))
    plt.bar(x_vals, scenario_aucs, color='skyblue', edgecolor='black', alpha=0.7)
    plt.xticks(x_vals, scenario_names, rotation=45, ha='right')
    plt.ylim([0, 1])
    plt.title("AUC of Opening Odds by Scenario")
    plt.ylabel("AUC")
    plt.tight_layout()

    png_path = "model_data/odds_data.png"
    plt.savefig(png_path)
    print(f"AUC chart saved to {png_path}")


if __name__ == "__main__":
    main()
